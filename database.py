import mysql.connector
from mysql.connector import Error
from datetime import datetime

class PolypDatabase:
    def __init__(self, host='localhost', user='root', password='22F01A05C6', database='polyp_detection'):
        self.host = host
        self.user = user
        self.password = password
        self.database = database
        self.connection = None
    
    def connect(self):
        """Create database connection"""
        try:
            self.connection = mysql.connector.connect(
                host=self.host,
                user=self.user,
                password=self.password,
                database=self.database
            )
            if self.connection.is_connected():
                print("✅ Connected to MySQL database")
                return True
        except Error as e:
            print(f"❌ Error: {e}")
            return False
    
    def create_tables(self):
        """Create simple tables"""
        cursor = self.connection.cursor()
        
        # Doctors table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS doctors (
                id INT PRIMARY KEY AUTO_INCREMENT,
                name VARCHAR(100) NOT NULL,
                email VARCHAR(100) UNIQUE NOT NULL,
                password VARCHAR(255) NOT NULL,
                specialization VARCHAR(100),
                phone VARCHAR(20),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Patients table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS patients (
                id INT PRIMARY KEY AUTO_INCREMENT,
                name VARCHAR(100) NOT NULL,
                age INT,
                gender ENUM('Male', 'Female', 'Other'),
                phone VARCHAR(20),
                email VARCHAR(100),
                address TEXT,
                doctor_id INT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (doctor_id) REFERENCES doctors(id)
            )
        """)
        
        # Patient Results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS patient_results (
                id INT PRIMARY KEY AUTO_INCREMENT,
                patient_id INT NOT NULL,
                doctor_id INT NOT NULL,
                image_filename VARCHAR(255),
                predicted_class VARCHAR(50) NOT NULL,
                confidence FLOAT NOT NULL,
                notes TEXT,
                test_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_id) REFERENCES patients(id),
                FOREIGN KEY (doctor_id) REFERENCES doctors(id)
            )
        """)
        
        self.connection.commit()
        print("✅ Tables created successfully")
    
    def add_doctor(self, name, email, password, specialization=None, phone=None):
        """Add new doctor"""
        cursor = self.connection.cursor()
        query = "INSERT INTO doctors (name, email, password, specialization, phone) VALUES (%s, %s, %s, %s, %s)"
        cursor.execute(query, (name, email, password, specialization, phone))
        self.connection.commit()
        return cursor.lastrowid
    
    def verify_doctor_login(self, email, password):
        """Verify doctor login"""
        cursor = self.connection.cursor(dictionary=True)
        query = "SELECT * FROM doctors WHERE email = %s AND password = %s"
        cursor.execute(query, (email, password))
        return cursor.fetchone()
    
    def add_patient(self, name, age, gender, phone=None, email=None, address=None, doctor_id=None):
        """Add new patient"""
        cursor = self.connection.cursor()
        query = """
            INSERT INTO patients (name, age, gender, phone, email, address, doctor_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        cursor.execute(query, (name, age, gender, phone, email, address, doctor_id))
        self.connection.commit()
        return cursor.lastrowid
    
    def get_all_patients(self):
        """Get all patients"""
        cursor = self.connection.cursor(dictionary=True)
        cursor.execute("SELECT * FROM patients ORDER BY created_at DESC")
        return cursor.fetchall()
    
    def get_patient_by_id(self, patient_id):
        """Get patient by ID"""
        cursor = self.connection.cursor(dictionary=True)
        cursor.execute("SELECT * FROM patients WHERE id = %s", (patient_id,))
        return cursor.fetchone()
    
    def add_patient_result(self, patient_id, doctor_id, image_filename, predicted_class, confidence, notes=None):
        """Add patient test result"""
        cursor = self.connection.cursor()
        query = """
            INSERT INTO patient_results (patient_id, doctor_id, image_filename, predicted_class, confidence, notes)
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        cursor.execute(query, (patient_id, doctor_id, image_filename, predicted_class, confidence, notes))
        self.connection.commit()
        return cursor.lastrowid
    
    def get_patient_results(self, patient_id):
        """Get all results for a patient"""
        cursor = self.connection.cursor(dictionary=True)
        query = """
            SELECT pr.*, p.name as patient_name, d.name as doctor_name
            FROM patient_results pr
            JOIN patients p ON pr.patient_id = p.id
            JOIN doctors d ON pr.doctor_id = d.id
            WHERE pr.patient_id = %s
            ORDER BY pr.test_date DESC
        """
        cursor.execute(query, (patient_id,))
        return cursor.fetchall()
    
    def get_all_results(self):
        """Get all test results"""
        cursor = self.connection.cursor(dictionary=True)
        query = """
            SELECT pr.*, p.name as patient_name, d.name as doctor_name
            FROM patient_results pr
            JOIN patients p ON pr.patient_id = p.id
            JOIN doctors d ON pr.doctor_id = d.id
            ORDER BY pr.test_date DESC
        """
        cursor.execute(query)
        return cursor.fetchall()
    
    def close(self):
        """Close connection"""
        if self.connection and self.connection.is_connected():
            self.connection.close()
            print("✅ Database connection closed")