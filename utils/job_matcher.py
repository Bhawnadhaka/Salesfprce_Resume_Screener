"""Job matching and scoring utilities with enhanced algorithms."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from collections import Counter

class JobMatcher:
    def __init__(self, job_description, salesforce_skills, scoring_weights):
        self.job_description = job_description
        self.salesforce_skills = salesforce_skills
        self.scoring_weights = scoring_weights
        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words='english', 
            max_features=1000,
            ngram_range=(1, 2),  # Include bigrams
            min_df=1,
            lowercase=True
        )
        
        # Preprocess job description once
        self.job_description_clean = self.preprocess_text(job_description)
        
    def preprocess_text(self, text):
        """Clean and preprocess text for better matching."""
        if not text:
            return ""
        
        # Convert to lowercase and remove extra whitespace
        text = re.sub(r'\s+', ' ', text.lower().strip())
        
        # Remove special characters but keep alphanumeric and spaces
        text = re.sub(r'[^a-zA-Z0-9\s+#.]', ' ', text)
        
        # Handle common programming/tech terms
        replacements = {
            'c++': 'cpp',
            'c#': 'csharp', 
            '.net': 'dotnet',
            'node.js': 'nodejs',
            'rest api': 'restapi',
            'soap api': 'soapapi'
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        return text
    
    def calculate_tfidf_similarity(self, resume_text):
        """Calculate TF-IDF cosine similarity between resume and job description."""
        try:
            if not resume_text or not self.job_description_clean:
                return 0.0
            
            resume_clean = self.preprocess_text(resume_text)
            documents = [self.job_description_clean, resume_clean]
            
            # Fit TF-IDF on both documents
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(documents)
            
            # Calculate cosine similarity
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0]
            
            return float(similarity)
            
        except Exception as e:
            print(f"❌ Error calculating TF-IDF similarity: {str(e)}")
            return 0.0
    
    def calculate_skills_match_score(self, resume_skills):
        """Calculate skills matching score with category weights."""
        if not resume_skills:
            return 0.0
        
        resume_skills_lower = [skill.lower().strip() for skill in resume_skills]
        
        total_score = 0.0
        total_weight = 0.0
        
        # Different weights for different skill categories
        category_weights = {
            'core_platform': 0.4,
            'integration': 0.3,
            'tools': 0.2,
            'certifications': 0.1
        }
        
        for category, skills in self.salesforce_skills.items():
            if category in category_weights:
                category_skills_lower = [skill.lower().strip() for skill in skills]
                
                # Count matches in this category
                matched_skills = set(resume_skills_lower) & set(category_skills_lower)
                
                if category_skills_lower:  # Avoid division by zero
                    category_score = len(matched_skills) / len(category_skills_lower)
                    total_score += category_score * category_weights[category]
                    total_weight += category_weights[category]
        
        # Normalize by total weight
        if total_weight > 0:
            return total_score / total_weight
        else:
            return 0.0
    
    def calculate_experience_score(self, experience_years):
        """Calculate experience score with more nuanced scoring."""
        if experience_years is None or experience_years < 0:
            return 0.0
        
        # More nuanced experience scoring
        if experience_years == 0:
            return 0.1  # Some credit for fresh graduates
        elif experience_years <= 1:
            return 0.3
        elif experience_years <= 2:
            return 0.5
        elif experience_years <= 3:
            return 0.7
        elif experience_years <= 5:
            return 0.9
        else:
            return 1.0  # 5+ years gets full score
    
    def calculate_certification_score(self, skills):
        """Calculate certification score with weighted importance."""
        if not skills:
            return 0.0
        
        # Salesforce certifications with different weights
        cert_weights = {
            'administrator': 0.3,
            'platform developer': 0.4,
            'app builder': 0.2,
            'advanced administrator': 0.4,
            'system architect': 0.5,
            'technical architect': 0.6
        }
        
        skills_lower = [skill.lower() for skill in skills]
        
        total_cert_score = 0.0
        max_possible_score = sum(cert_weights.values())
        
        for cert, weight in cert_weights.items():
            # Check if any skill contains the certification keyword
            if any(cert in skill for skill in skills_lower):
                total_cert_score += weight
        
        # Normalize to 0-1 range
        return min(total_cert_score / max_possible_score, 1.0) if max_possible_score > 0 else 0.0
    
    def calculate_education_score(self, education):
        """Calculate education score with field-specific bonuses."""
        if not education:
            return 0.0
        
        education_lower = [ed.lower() for ed in education]
        
        base_scores = {
            'phd': 1.0,
            'master': 0.9,
            'mba': 0.8,
            'bachelor': 0.7,
            'engineering': 0.8,
            'diploma': 0.5
        }
        
        # Technical field bonus
        tech_bonus_keywords = ['computer', 'information', 'software', 'engineering', 'technology']
        has_tech_background = any(
            any(keyword in ed for keyword in tech_bonus_keywords) 
            for ed in education_lower
        )
        
        # Calculate base score
        max_education_score = 0.0
        for ed in education_lower:
            for level, score in base_scores.items():
                if level in ed:
                    max_education_score = max(max_education_score, score)
        
        # Apply tech bonus
        if has_tech_background and max_education_score > 0:
            max_education_score = min(max_education_score * 1.1, 1.0)
        
        return max_education_score
    
    def calculate_keyword_density_score(self, resume_text):
        """Calculate score based on Salesforce keyword density."""
        if not resume_text:
            return 0.0
        
        text_lower = resume_text.lower()
        total_words = len(text_lower.split())
        
        if total_words == 0:
            return 0.0
        
        # Key Salesforce terms
        key_terms = [
            'salesforce', 'apex', 'lightning', 'soql', 'visualforce',
            'workflow', 'trigger', 'process builder', 'flow', 'crm'
        ]
        
        keyword_count = 0
        for term in key_terms:
            keyword_count += text_lower.count(term)
        
        # Calculate density (keywords per 100 words)
        density = (keyword_count / total_words) * 100
        
        # Convert to 0-1 score (cap at reasonable maximum)
        return min(density / 5.0, 1.0)  # 5% density = full score
    
    def calculate_overall_score(self, resume_data):
        """Calculate comprehensive overall relevance score."""
        try:
            # Individual component scores
            tfidf_score = self.calculate_tfidf_similarity(resume_data.get('raw_text', ''))
            skills_score = self.calculate_skills_match_score(resume_data.get('skills', []))
            experience_score = self.calculate_experience_score(resume_data.get('experience_years', 0))
            cert_score = self.calculate_certification_score(resume_data.get('skills', []))
            edu_score = self.calculate_education_score(resume_data.get('education', []))
            keyword_density = self.calculate_keyword_density_score(resume_data.get('raw_text', ''))
            
            # Enhanced scoring weights
            enhanced_weights = {
                'tfidf': 0.25,
                'skills': 0.30,
                'experience': 0.20,
                'certifications': 0.15,
                'education': 0.05,
                'keyword_density': 0.05
            }
            
            # Calculate weighted overall score
            overall_score = (
                tfidf_score * enhanced_weights['tfidf'] +
                skills_score * enhanced_weights['skills'] +
                experience_score * enhanced_weights['experience'] +
                cert_score * enhanced_weights['certifications'] +
                edu_score * enhanced_weights['education'] +
                keyword_density * enhanced_weights['keyword_density']
            )
            
            # Ensure score is between 0 and 1
            overall_score = max(0.0, min(1.0, overall_score))
            
            return {
                'overall_score': overall_score,
                'tfidf_score': tfidf_score,
                'skills_score': skills_score,
                'experience_score': experience_score,
                'certification_score': cert_score,
                'education_score': edu_score,
                'keyword_density_score': keyword_density
            }
            
        except Exception as e:
            print(f"❌ Error calculating overall score for {resume_data.get('filename', 'unknown')}: {str(e)}")
            return {
                'overall_score': 0.0,
                'tfidf_score': 0.0,
                'skills_score': 0.0,
                'experience_score': 0.0,
                'certification_score': 0.0,
                'education_score': 0.0,
                'keyword_density_score': 0.0
            }
    
    def classify_relevance(self, overall_score):
        """Classify resume relevance with refined thresholds."""
        if overall_score >= 0.75:
            return "Highly Relevant"
        elif overall_score >= 0.50:
            return "Moderate"
        else:
            return "Irrelevant"
    
    def get_top_matching_skills(self, resume_skills, top_n=5):
        """Get top matching skills between resume and job requirements."""
        if not resume_skills:
            return []
        
        resume_skills_lower = [skill.lower() for skill in resume_skills]
        all_sf_skills = []
        
        for category_skills in self.salesforce_skills.values():
            all_sf_skills.extend([skill.lower() for skill in category_skills])
        
        matched_skills = []
        for resume_skill in resume_skills:
            if resume_skill.lower() in all_sf_skills:
                matched_skills.append(resume_skill)
        
        return matched_skills[:top_n]

# Test function
def test_job_matcher():
    """Test the job matcher functionality."""
    sample_jd = """
    We are looking for a Salesforce Developer with experience in Apex, Lightning, and SOQL.
    Must have Salesforce certifications and 3+ years of experience.
    """
    
    sample_skills = {
        'core_platform': ['Apex', 'Lightning', 'SOQL'],
        'certifications': ['Administrator', 'Platform Developer']
    }
    
    sample_weights = {
        'skills_match': 0.4,
        'experience': 0.3,
        'certifications': 0.2,
        'education': 0.1
    }
    
    matcher = JobMatcher(sample_jd, sample_skills, sample_weights)
    
    sample_resume = {
        'raw_text': 'Experienced Salesforce Developer with Apex and Lightning skills. 5 years experience.',
        'skills': ['Apex', 'Lightning', 'SOQL'],
        'experience_years': 5,
        'education': ['Bachelor'],
        'filename': 'test.txt'
    }
    
    scores = matcher.calculate_overall_score(sample_resume)
    print("Test Job Matcher:")
    for key, value in scores.items():
        print(f"{key}: {value:.3f}")

if __name__ == "__main__":
    test_job_matcher()
