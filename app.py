from flask import Flask, render_template, request, redirect, url_for, session, flash
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from t5_suggester import ClinicalSuggestionGenerator
import os
from werkzeug.utils import secure_filename
from database import PolypDatabase

app = Flask(__name__)
app.secret_key = 'polyp_secret_key_2024'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Database connection
db = PolypDatabase(password='22F01A05C6') 
db.connect()

# Model settings - should match the model
LATENT_DIM = 256  
IMAGE_SIZE = (128, 128) 
class_names = ['normal-cecum', 'dyed-lifted-polyps', 'esophagitis','polyp-adenomatous','ulcerative-colitis']  
num_classes = len(class_names)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# MODEL CLASSES 
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels)
        )
        self.relu = nn.ReLU()
    
    def forward(self, x):
        return self.relu(x + self.block(x))

class PolypVAE(nn.Module):
    def __init__(self):
        super(PolypVAE, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            ResidualBlock(64),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            ResidualBlock(128),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            ResidualBlock(256),
            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            ResidualBlock(512),
        )
        
        self.fc_mu = nn.Linear(512 * 8 * 8, LATENT_DIM)
        self.fc_logvar = nn.Linear(512 * 8 * 8, LATENT_DIM)
        self.fc_decode = nn.Linear(LATENT_DIM, 512 * 8 * 8)
        
        self.decoder = nn.Sequential(
            ResidualBlock(512),
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            ResidualBlock(256),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            ResidualBlock(128),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            ResidualBlock(64),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1),
            nn.Tanh()
        )
    
    def encode(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        logvar = torch.clamp(logvar, min=-10, max=10)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        x = self.fc_decode(z)
        x = x.view(x.size(0), 512, 8, 8)
        return self.decoder(x)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decode(z)
        return reconstructed, mu, logvar

class PolypClassifier(nn.Module):
    def __init__(self, vae_model):
        super(PolypClassifier, self).__init__()
        self.vae = vae_model
        
        self.classifier = nn.Sequential(
            nn.Linear(LATENT_DIM, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 384),
            nn.BatchNorm1d(384),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.25),
            nn.Linear(384, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        mu, logvar = self.vae.encode(x)
        z = mu
        output = self.classifier(z)
        return output


# LOAD TRAINED MODEL

print("Loading trained model...")
vae = PolypVAE()
classifier = PolypClassifier(vae).to(device)

# Try to load the classifier model
model_file = 'latentpolyp_classifier.pth'
model_loaded = False

if os.path.exists(model_file):
    try:
        checkpoint = torch.load(model_file, map_location=device)

        # If the checkpoint is a dictionary with "model_state_dict"
        if "model_state_dict" in checkpoint:
            classifier.load_state_dict(checkpoint["model_state_dict"])
            print("✅ Classifier weights loaded from checkpoint")

            # If you also saved the VAE weights separately, load them too
            if "vae_state_dict" in checkpoint:
                vae.load_state_dict(checkpoint["vae_state_dict"])
                print("✅ VAE weights loaded from checkpoint")
        else:
            # If it's already a raw state_dict
            classifier.load_state_dict(checkpoint)
            print("✅ Classifier weights loaded from raw state_dict")

        classifier.eval()
        model_loaded = True
        print(f"✅ Model loaded successfully from {model_file}!")
    except Exception as e:
        print(f"❌ Error loading {model_file}: {e}")

if not model_loaded:
    print("❌ Could not load model. Available .pth files:")
    print([f for f in os.listdir('.') if f.endswith('.pth')])
    print("Make sure 'latentpolyp_classifier.pth' is in the same directory")
# Load T5 Suggestion Generator
print("Loading T5 Clinical Suggestion Generator...")
try:
    t5_generator = ClinicalSuggestionGenerator(model_name='t5-small')
    t5_loaded = True
    print("✅ T5 model loaded successfully!")
except Exception as e:
    print(f"⚠️ T5 model loading failed: {e}")
    t5_loaded = False

# IMAGE PREPROCESSING 


transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ROUTES


@app.route('/')
def index():
    # if 'doctor_id' in session:
    #     return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        doctor = db.verify_doctor_login(email, password)
        if doctor:
            session['doctor_id'] = doctor['id']
            session['doctor_name'] = doctor['name']
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid credentials!', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully!', 'success')
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'doctor_id' not in session:
        return redirect(url_for('login'))
    
    patients = db.get_all_patients()
    results = db.get_all_results()
    return render_template('dashboard.html', patients=patients, results=results)

@app.route('/add_patient', methods=['GET', 'POST'])
def add_patient():
    if 'doctor_id' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        name = request.form['name']
        age = request.form['age']
        gender = request.form['gender']
        phone = request.form.get('phone')
        email = request.form.get('email')
        address = request.form.get('address')
        
        patient_id = db.add_patient(name, age, gender, phone, email, address, session['doctor_id'])
        flash(f'Patient {name} added successfully!', 'success')
        return redirect(url_for('dashboard'))
    
    return render_template('add_patient.html')

@app.route('/patient/<int:patient_id>')
def patient_details(patient_id):
    if 'doctor_id' not in session:
        return redirect(url_for('login'))
    
    patient = db.get_patient_by_id(patient_id)
    results = db.get_patient_results(patient_id)
    return render_template('patient_details.html', patient=patient, results=results)

@app.route('/predict/<int:patient_id>', methods=['GET', 'POST'])
def predict(patient_id):
    if 'doctor_id' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        if 'image' not in request.files:
            flash('No image uploaded!', 'error')
            return redirect(request.url)
        
        file = request.files['image']
        if file.filename == '':
            flash('No image selected!', 'error')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            try:
                # Load and preprocess image
                image = Image.open(filepath).convert('RGB')
                image_tensor = transform(image).unsqueeze(0).to(device)
                
                # Make prediction
                with torch.no_grad():
                    output = classifier(image_tensor)
                    probabilities = torch.nn.functional.softmax(output, dim=1)
                    confidence, predicted = torch.max(probabilities, 1)
                    
                    predicted_class = class_names[predicted.item()]
                    confidence_score = confidence.item()
                
                # Get doctor's input notes
                doctor_notes = request.form.get('notes', '')
                
                # Get patient info and history for T5
                patient = db.get_patient_by_id(patient_id)
                previous_results = db.get_patient_results(patient_id)
                
                # Generate AI suggestions using T5
                ai_suggestions = None
                if t5_loaded:
                    try:
                        ai_suggestions = t5_generator.generate_suggestions(
                            patient_name=patient['name'],
                            age=patient['age'],
                            gender=patient['gender'],
                            predicted_class=predicted_class,
                            confidence=confidence_score * 100,
                            doctor_notes=doctor_notes,
                            previous_results=previous_results
                        )
                    except Exception as e:
                        print(f"T5 generation error: {e}")
                        ai_suggestions = None
                
                # Prepare notes for database
                combined_notes = f"Doctor's Notes: {doctor_notes}\n\n"
                if ai_suggestions:
                    combined_notes += f"AI Treatment Suggestion: {ai_suggestions['treatment']}\n"
                    combined_notes += f"AI Risk Assessment: {ai_suggestions['risk']}\n"
                    combined_notes += f"AI Follow-up Plan: {ai_suggestions['followup']}"
                
                # Save result to database
                result_id = db.add_patient_result(
                    patient_id, 
                    session['doctor_id'], 
                    filename, 
                    predicted_class, 
                    confidence_score, 
                    combined_notes
                )
                
                # Store AI suggestions in session for display
                if ai_suggestions:
                    session['last_suggestions'] = ai_suggestions
                    session['last_result_id'] = result_id
                
                flash(f'✅ Prediction: {predicted_class.replace("-", " ").title()} (Confidence: {confidence_score*100:.2f}%)', 'success')
                return redirect(url_for('result_view', result_id=result_id))
            
            except Exception as e:
                flash(f'Error processing image: {str(e)}', 'error')
                return redirect(request.url)
        else:
            flash('Invalid file type! Only PNG, JPG, JPEG allowed.', 'error')
            return redirect(request.url)
    
    patient = db.get_patient_by_id(patient_id)
    return render_template('predict.html', patient=patient)
@app.route('/result/<int:result_id>')
def result_view(result_id):
    if 'doctor_id' not in session:
        return redirect(url_for('login'))
    
    # Get result from database
    cursor = db.connection.cursor(dictionary=True)
    query = """
        SELECT pr.*, p.name as patient_name, p.age, p.gender, d.name as doctor_name
        FROM patient_results pr
        JOIN patients p ON pr.patient_id = p.id
        JOIN doctors d ON pr.doctor_id = d.id
        WHERE pr.id = %s
    """
    cursor.execute(query, (result_id,))
    result = cursor.fetchone()
    
    # Get AI suggestions from session if available
    ai_suggestions = None
    if 'last_result_id' in session and session['last_result_id'] == result_id:
        ai_suggestions = session.get('last_suggestions')
    
    return render_template('result.html', result=result, ai_suggestions=ai_suggestions)

if __name__ == '__main__':
    # Create uploads folder if it doesn't exist
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    print("🚀 Starting Polyp Detection Web Application")
    print(f"📍 URL: http://localhost:5000")
    app.run(debug=True, port=5000)