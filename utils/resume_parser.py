"""Resume parsing utilities with enhanced extraction capabilities."""

import os
import re
import PyPDF2
from docx import Document
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
import spacy

# Download required NLTK data
def ensure_nltk_data():
    """Ensure required NLTK data is available."""
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('corpora/stopwords')
    except LookupError:
        print("📥 Downloading NLTK data...")
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)

ensure_nltk_data()

class ResumeParser:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        
        # Load spacy model for NER
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("⚠️  spaCy English model not found. Name extraction will be limited.")
            print("   Install with: python -m spacy download en_core_web_sm")
            self.nlp = None
    
    def extract_text_from_pdf(self, file_path):
        """Extract text from PDF file."""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            print(f"❌ Error reading PDF {file_path}: {str(e)}")
            return ""
    
    def extract_text_from_docx(self, file_path):
        """Extract text from DOCX file."""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            print(f"❌ Error reading DOCX {file_path}: {str(e)}")
            return ""
    
    def extract_text_from_txt(self, file_path):
        """Extract text from TXT file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, 'r', encoding='latin-1') as file:
                    return file.read()
            except Exception as e:
                print(f"❌ Error reading TXT {file_path}: {str(e)}")
                return ""
        except Exception as e:
            print(f"❌ Error reading TXT {file_path}: {str(e)}")
            return ""
    
    def extract_text(self, file_path):
        """Extract text based on file extension."""
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()
        
        if ext == '.pdf':
            return self.extract_text_from_pdf(file_path)
        elif ext in ['.docx', '.doc']:
            return self.extract_text_from_docx(file_path)
        elif ext == '.txt':
            return self.extract_text_from_txt(file_path)
        else:
            print(f"⚠️  Unsupported file format: {ext}")
            return ""
    
    def extract_name(self, text):
        """Extract candidate name using multiple approaches."""
        if not text:
            return "Unknown"
            
        # Method 1: Use spaCy NER if available
        if self.nlp:
            doc = self.nlp(text[:1000])  # Process first 1000 characters
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    # Basic validation - should be 2-4 words, no numbers
                    name_parts = ent.text.split()
                    if 2 <= len(name_parts) <= 4 and all(part.isalpha() for part in name_parts):
                        return ent.text.title()
        
        # Method 2: Look for common patterns in first few lines
        lines = text.split('\n')[:10]  # Check first 10 lines
        
        for line in lines:
            line = line.strip()
            if len(line) < 50 and len(line) > 5:  # Reasonable name length
                # Check if line looks like a name (2-4 words, mostly alphabetic)
                words = line.split()
                if 2 <= len(words) <= 4:
                    if all(word.replace('.', '').isalpha() for word in words):
                        return ' '.join(words).title()
        
        return "Unknown"
    
    def extract_email(self, text):
        """Extract email address using regex."""
        if not text:
            return "Not found"
            
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        
        # Return the first valid email found
        for email in emails:
            if '.' in email and '@' in email:
                return email.lower()
        
        return "Not found"
    
    def extract_phone(self, text):
        """Extract phone number using multiple patterns."""
        if not text:
            return "Not found"
            
        # Multiple phone patterns for Indian numbers
        phone_patterns = [
            r'\+91[-\s]?[6789]\d{9}',  # +91 format
            r'91[-\s]?\d{9}',    # 91 format
            r'\d{9}',            # 10 digit format
            r'\(\d{3}\)[-\s]?\d{3}[-\s]?\d{4}',  # (xxx) xxx-xxxx
            r'\d{3}[-\s]?\d{3}[-\s]?\d{4}'       # xxx-xxx-xxxx
        ]
        
        for pattern in phone_patterns:
            phones = re.findall(pattern, text)
            if phones:
                # Clean and format the phone number
                phone = phones[0].replace('-', '').replace(' ', '').replace('(', '').replace(')', '')
                return phone
        
        return "Not found"
    
    def extract_experience_years(self, text):
        """Extract years of experience using comprehensive patterns."""
        if not text:
            return 0
            
        text_lower = text.lower()
        
        # Multiple patterns to catch different ways of mentioning experience
        patterns = [
            r'(\d+)[\+\s]*(?:years?|yrs?)[\s]*(?:of\s*)?(?:experience|exp)',
            r'(?:experience|exp)[\s]*(?:of\s*)?(\d+)[\+\s]*(?:years?|yrs?)',
            r'(\d+)[\+\s]*(?:years?|yrs?)[\s]*(?:in|with|as)',
            r'over[\s]*(\d+)[\+\s]*(?:years?|yrs?)',
            r'more\s*than[\s]*(\d+)[\+\s]*(?:years?|yrs?)',
            r'(\d+)[\+\s]*(?:years?|yrs?)[\s]*of\s*(?:professional|total|overall)',
            r'total[\s]*(?:of\s*)?(\d+)[\+\s]*(?:years?|yrs?)',
            r'(\d{4})[-\s]*(?:to\s*)?(\d{4}|\bpresent\b|\bcurrent\b)',  # Date ranges
        ]
        
        max_years = 0
        
        for pattern in patterns[:-1]:  # Regular experience patterns
            matches = re.findall(pattern, text_lower)
            for match in matches:
                try:
                    years = int(match)
                    if 0 <= years <= 50:  # Reasonable range
                        max_years = max(max_years, years)
                except (ValueError, TypeError):
                    continue
        
        # Handle date ranges (last pattern)
        date_matches = re.findall(patterns[-1], text_lower)
        for match in date_matches:
            try:
                start_year = int(match[0])
                end_year = 2024 if match[1] in ['present', 'current'] else int(match[1])
                
                if 1990 <= start_year <= 2024 and start_year <= end_year <= 2024:
                    years = end_year - start_year
                    if years <= 50:  # Reasonable range
                        max_years = max(max_years, years)
            except (ValueError, TypeError):
                continue
        
        return max_years
    
    def extract_skills(self, text, skill_keywords):
        """Extract skills based on keyword matching with improved accuracy."""
        if not text:
            return []
            
        text_lower = text.lower()
        found_skills = set()  # Use set to avoid duplicates
        
        # Flatten all skills from different categories
        all_skills = []
        for category, skills in skill_keywords.items():
            all_skills.extend(skills)
        
        for skill in all_skills:
            skill_lower = skill.lower()
            
            # Check for exact matches and word boundary matches
            if skill_lower in text_lower:
                # Use word boundaries for better matching
                pattern = r'\b' + re.escape(skill_lower) + r'\b'
                if re.search(pattern, text_lower):
                    found_skills.add(skill)
        
        return list(found_skills)
    
    def extract_education(self, text):
        """Extract education information with better detection."""
        if not text:
            return []
            
        text_lower = text.lower()
        education_found = set()
        
        # Education keywords and their normalized forms
        education_mapping = {
            'bachelor': ['bachelor', 'b.tech', 'b.sc', 'b.e', 'be', 'btech', 'bsc'],
            'master': ['master', 'm.tech', 'm.sc', 'm.e', 'me', 'mtech', 'msc', 'masters'],
            'mba': ['mba', 'master of business administration'],
            'phd': ['phd', 'ph.d', 'doctorate', 'doctoral'],
            'diploma': ['diploma', 'polytechnic'],
            'engineering': ['engineering', 'engineer']
        }
        
        for normalized_term, variants in education_mapping.items():
            for variant in variants:
                if variant in text_lower:
                    education_found.add(normalized_term)
                    break  # Found one variant, move to next normalized term
        
        return list(education_found)
    
    def extract_location(self, text):
        """Extract location/city information."""
        if not text:
            return "Unknown"
            
        # Indian cities (common ones)
        cities = [
            'mumbai', 'delhi', 'bangalore', 'bengaluru', 'chennai', 'hyderabad', 
            'pune', 'kolkata', 'ahmedabad', 'jaipur', 'surat', 'lucknow',
            'kanpur', 'nagpur', 'indore', 'thane', 'bhopal', 'visakhapatnam',
            'patna', 'vadodara', 'ghaziabad', 'ludhiana', 'agra', 'nashik',
            'faridabad', 'meerut', 'rajkot', 'kalyan', 'vasai', 'varanasi',
            'srinagar', 'aurangabad', 'dhanbad', 'amritsar', 'navi mumbai',
            'allahabad', 'prayagraj', 'howrah', 'ranchi', 'gwalior', 'jabalpur',
            'coimbatore', 'vijayawada', 'jodhpur', 'madurai', 'raipur', 'kota'
        ]
        
        text_lower = text.lower()
        
        # Look for location patterns
        location_patterns = [
            r'location[:\-\s]*([a-zA-Z\s,]+)',
            r'address[:\-\s]*([a-zA-Z\s,]+)',
            r'based\s+(?:in|at)\s+([a-zA-Z\s,]+)',
            r'from\s+([a-zA-Z\s,]+),?\s+india',
        ]
        
        for pattern in location_patterns:
            matches = re.findall(pattern, text_lower)
            for match in matches:
                location = match.strip().replace(',', ' ').split()
                for city in cities:
                    if city in ' '.join(location):
                        return city.title()
        
        # Direct city matching
        for city in cities:
            if city in text_lower:
                return city.title()
        
        return "Unknown"
    
    def parse_resume(self, file_path, skill_keywords):
        """Parse a single resume and extract all information."""
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return None
        
        # Extract text
        text = self.extract_text(file_path)
        
        if not text or len(text.strip()) < 50:
            print(f"⚠️  Insufficient text extracted from {file_path}")
            return None
        
        # Extract all information
        parsed_data = {
            'filename': os.path.basename(file_path),
            'name': self.extract_name(text),
            'email': self.extract_email(text),
            'phone': self.extract_phone(text),
            'location': self.extract_location(text),
            'experience_years': self.extract_experience_years(text),
            'skills': self.extract_skills(text, skill_keywords),
            'education': self.extract_education(text),
            'raw_text': text,
            'text_length': len(text),
            'word_count': len(text.split())
        }
        
        return parsed_data

# Test function
def test_parser():
    """Test the resume parser with a sample text."""
    sample_text = """
    John Doe
    Email: john.doe@example.com  
    Phone: +91-9876543210
    Location: Bangalore, India
    
    Experienced Salesforce Developer with 5 years of experience in Apex, Lightning, and SOQL.
    
    Skills: Salesforce, Apex Programming, Lightning Web Components, SOQL, Process Builder
    Education: Bachelor of Technology in Computer Science
    """
    
    parser = ResumeParser()
    
    print("Testing Resume Parser:")
    print(f"Name: {parser.extract_name(sample_text)}")
    print(f"Email: {parser.extract_email(sample_text)}")
    print(f"Phone: {parser.extract_phone(sample_text)}")
    print(f"Experience: {parser.extract_experience_years(sample_text)} years")
    print(f"Location: {parser.extract_location(sample_text)}")

if __name__ == "__main__":
    test_parser()
