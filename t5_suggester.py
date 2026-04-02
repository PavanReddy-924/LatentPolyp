import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import warnings
warnings.filterwarnings('ignore')

class ClinicalSuggestionGenerator:
    def __init__(self, model_name='t5-small'):  # Using t5-small for faster loading
        print("Loading T5 model for clinical suggestions...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(self.device)
        print(f"✅ T5 model loaded on {self.device}")
    
    def generate_suggestions(self, patient_name, age, gender, predicted_class, confidence, 
                           doctor_notes, previous_results):
        """Generate clinical suggestions based on all available information"""
        
        # Build prompt
        prompt = f"""Generate clinical recommendations for a patient.
        
Patient: {patient_name}, Age: {age}, Gender: {gender}
Current Diagnosis: {predicted_class} (Confidence: {confidence:.1f}%)
Doctor's Notes: {doctor_notes if doctor_notes else 'None'}

Previous Test History:
{self._format_history(previous_results)}

Provide three specific suggestions:
1. Treatment Recommendation
2. Risk Assessment  
3. Follow-up Schedule
"""
        
        # Generate
        input_text = f"generate clinical suggestions: {prompt}"
        inputs = self.tokenizer(input_text, return_tensors='pt', max_length=512, 
                               truncation=True).to(self.device)
        
        outputs = self.model.generate(
            inputs.input_ids,
            max_length=200,
            num_beams=4,
            temperature=0.7,
            early_stopping=True,
            no_repeat_ngram_size=2
        )
        
        suggestion_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return self._parse_suggestions(suggestion_text)
    
    def _format_history(self, previous_results):
        """Format previous test results"""
        if not previous_results or len(previous_results) == 0:
            return "No previous test records."
        
        history = ""
        for i, result in enumerate(previous_results[:3], 1):
            date = result['test_date'].strftime('%Y-%m-%d')
            history += f"{i}. {date}: {result['predicted_class']}"
            if result.get('notes'):
                history += f" - {result['notes'][:50]}"
            history += "\n"
        return history
    
    def _parse_suggestions(self, text):
        """Parse T5 output into structured suggestions"""
        lines = [line.strip() for line in text.split('.') if line.strip()]
        
        suggestions = {
            'treatment': lines[0] + '.' if len(lines) > 0 else 'Continue monitoring.',
            'risk': lines[1] + '.' if len(lines) > 1 else 'Moderate risk level.',
            'followup': lines[2] + '.' if len(lines) > 2 else 'Schedule follow-up in 3-6 months.'
        }
        
        return suggestions