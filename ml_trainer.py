"""Machine Learning model training for resume classification with enhanced features."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
import json
import os
from config import MODELS_DIR, ML_SETTINGS

class ResumeMLTrainer:
    def __init__(self):
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=ML_SETTINGS['max_features_tfidf'], 
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        
        # Try both Random Forest and Gradient Boosting
        self.classifiers = {
            'random_forest': RandomForestClassifier(
                n_estimators=ML_SETTINGS['n_estimators'],
                random_state=ML_SETTINGS['random_state'],
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight='balanced'
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100,
                random_state=ML_SETTINGS['random_state'],
                max_depth=6,
                learning_rate=0.1
            )
        }
        
        self.best_classifier = None
        self.best_model_name = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = []
        
        # Ensure models directory exists
        os.makedirs(MODELS_DIR, exist_ok=True)
    
    def extract_advanced_features(self, resume_data_list):
        """Extract comprehensive features from parsed resume data."""
        features = []
        
        for resume in resume_data_list:
            # Basic features
            feature_vector = {
                'experience_years': resume.get('experience_years', 0),
                'skills_count': len(resume.get('skills', [])),
                'education_count': len(resume.get('education', [])),
                'email_present': 1 if resume.get('email', 'Not found') != 'Not found' else 0,
                'phone_present': 1 if resume.get('phone', 'Not found') != 'Not found' else 0,
                'text_length': len(resume.get('raw_text', '')),
                'word_count': resume.get('word_count', 0),
            }
            
            # Text quality features
            raw_text = resume.get('raw_text', '')
            if raw_text:
                words = raw_text.split()
                feature_vector['avg_word_length'] = np.mean([len(word) for word in words]) if words else 0
                feature_vector['unique_words_ratio'] = len(set(words)) / len(words) if words else 0
                feature_vector['uppercase_ratio'] = sum(1 for c in raw_text if c.isupper()) / len(raw_text) if raw_text else 0
            else:
                feature_vector['avg_word_length'] = 0
                feature_vector['unique_words_ratio'] = 0
                feature_vector['uppercase_ratio'] = 0
            
            # Salesforce-specific features
            sf_core_skills = ['apex', 'salesforce', 'lightning', 'soql', 'visualforce', 'workflow', 'trigger']
            sf_advanced_skills = ['integration', 'api', 'batch', 'future', 'queueable', 'platform events']
            sf_tools = ['data loader', 'workbench', 'cli', 'sfdx', 'sandbox']
            
            resume_skills_lower = [skill.lower() for skill in resume.get('skills', [])]
            
            feature_vector['sf_core_skills_count'] = sum(
                1 for skill in resume_skills_lower 
                if any(sf_skill in skill for sf_skill in sf_core_skills)
            )
            
            feature_vector['sf_advanced_skills_count'] = sum(
                1 for skill in resume_skills_lower 
                if any(sf_skill in skill for sf_skill in sf_advanced_skills)
            )
            
            feature_vector['sf_tools_count'] = sum(
                1 for skill in resume_skills_lower 
                if any(sf_tool in skill for sf_tool in sf_tools)
            )
            
            # Certification features
            cert_keywords = ['certified', 'certification', 'administrator', 'developer', 'architect']
            feature_vector['certification_count'] = sum(
                1 for skill in resume_skills_lower 
                if any(cert in skill for cert in cert_keywords)
            )
            
            # Experience quality features
            exp_years = feature_vector['experience_years']
            feature_vector['exp_category'] = 0 if exp_years <= 2 else 1 if exp_years <= 5 else 2
            feature_vector['exp_skills_ratio'] = feature_vector['skills_count'] / max(exp_years, 1)
            
            # Education features
            education = resume.get('education', [])
            education_lower = [ed.lower() for ed in education]
            feature_vector['has_bachelor'] = 1 if any('bachelor' in ed for ed in education_lower) else 0
            feature_vector['has_master'] = 1 if any('master' in ed for ed in education_lower) else 0
            feature_vector['has_engineering'] = 1 if any('engineering' in ed for ed in education_lower) else 0
            
            # Location feature (major tech cities)
            tech_cities = ['bangalore', 'mumbai', 'delhi', 'hyderabad', 'pune', 'chennai']
            location = resume.get('location', '').lower()
            feature_vector['tech_city'] = 1 if any(city in location for city in tech_cities) else 0
            
            features.append(feature_vector)
        
        return pd.DataFrame(features)
    
    def prepare_training_data(self, parsed_resumes, labels_file):
        """Prepare comprehensive features and labels for training."""
        # Load labels
        try:
            with open(labels_file, 'r', encoding='utf-8') as f:
                labels_data = json.load(f)
        except Exception as e:
            raise ValueError(f"Error loading labels file: {e}")
        
        # Create label mapping
        label_map = {item['filename']: item['label'] for item in labels_data}
        
        # Extract features and labels
        features_list = []
        labels_list = []
        texts = []
        
        for resume in parsed_resumes:
            filename = resume['filename']
            if filename in label_map:
                features_list.append(resume)
                labels_list.append(label_map[filename])
                texts.append(resume.get('raw_text', ''))
        
        if not features_list:
            raise ValueError("No matching resumes found for training labels")
        
        print(f"📊 Preparing training data for {len(features_list)} resumes")
        
        # Extract structured features
        feature_df = self.extract_advanced_features(features_list)
        self.feature_names = list(feature_df.columns)
        
        # Extract TF-IDF features
        print("🔍 Extracting TF-IDF features...")
        tfidf_features = self.tfidf_vectorizer.fit_transform(texts).toarray()
        
        # Scale structured features
        scaled_features = self.scaler.fit_transform(feature_df.values)
        
        # Combine features
        combined_features = np.hstack([scaled_features, tfidf_features])
        
        return combined_features, labels_list, feature_df
    
    def train_and_evaluate_models(self, X, y):
        """Train multiple models and select the best one."""
        print("🤖 Training multiple models...")
        
        best_score = 0
        best_model = None
        best_name = None
        model_scores = {}
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=ML_SETTINGS['test_size'], 
            random_state=ML_SETTINGS['random_state'], 
            stratify=y
        )
        
        for name, classifier in self.classifiers.items():
            print(f"   Training {name}...")
            
            # Train model
            classifier.fit(X_train, y_train)
            
            # Evaluate on test set
            test_score = classifier.score(X_test, y_test)
            
            # Cross-validation score
            cv_scores = cross_val_score(classifier, X_train, y_train, cv=5)
            avg_cv_score = np.mean(cv_scores)
            
            model_scores[name] = {
                'test_score': test_score,
                'cv_score': avg_cv_score,
                'cv_std': np.std(cv_scores)
            }
            
            print(f"     Test accuracy: {test_score:.3f}")
            print(f"     CV accuracy: {avg_cv_score:.3f} (±{np.std(cv_scores):.3f})")
            
            # Select best model based on CV score
            if avg_cv_score > best_score:
                best_score = avg_cv_score
                best_model = classifier
                best_name = name
        
        # Set best model
        self.best_classifier = best_model
        self.best_model_name = best_name
        
        # Final evaluation
        y_pred = best_model.predict(X_test)
        
        print(f"\n🏆 Best model: {best_name}")
        print(f"📊 Final test accuracy: {accuracy_score(y_test, y_pred):.3f}")
        print("\n📋 Detailed Classification Report:")
        print(classification_report(y_test, y_pred))
        
        return model_scores, (X_test, y_test, y_pred)
    
    def get_feature_importance(self):
        """Get feature importance from the trained model."""
        if not self.is_trained or self.best_classifier is None:
            return None
        
        if hasattr(self.best_classifier, 'feature_importances_'):
            # Get structured feature importance
            n_structured_features = len(self.feature_names)
            structured_importance = self.best_classifier.feature_importances_[:n_structured_features]
            
            # Create feature importance dictionary
            feature_importance = dict(zip(self.feature_names, structured_importance))
            
            # Sort by importance
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            
            return sorted_features
        
        return None
    
    def train(self, parsed_resumes, labels_file):
        """Main training function with comprehensive evaluation."""
        print("🚀 Starting ML model training...")
        print("=" * 50)
        
        try:
            # Prepare training data
            X, y, feature_df = self.prepare_training_data(parsed_resumes, labels_file)
            
            print(f"📊 Training data shape: {X.shape}")
            print(f"📈 Label distribution: {pd.Series(y).value_counts().to_dict()}")
            
            # Train and evaluate models
            model_scores, (X_test, y_test, y_pred) = self.train_and_evaluate_models(X, y)
            
            self.is_trained = True
            
            # Feature importance
            feature_importance = self.get_feature_importance()
            if feature_importance:
                print(f"\n🎯 Top 10 Important Features:")
                for feature, importance in feature_importance[:10]:
                    print(f"   {feature}: {importance:.4f}")
            
            # Save training results
            training_results = {
                'model_scores': model_scores,
                'best_model': self.best_model_name,
                'feature_importance': feature_importance,
                'training_data_shape': X.shape,
                'label_distribution': pd.Series(y).value_counts().to_dict()
            }
            
            return training_results
            
        except Exception as e:
            print(f"❌ Error during training: {e}")
            raise
    
    def predict(self, resume_data):
        """Predict relevance for a single resume with confidence scores."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        try:
            # Extract features
            feature_df = self.extract_advanced_features([resume_data])
            
            # TF-IDF features
            tfidf_features = self.tfidf_vectorizer.transform([resume_data.get('raw_text', '')]).toarray()
            
            # Scale structured features
            scaled_features = self.scaler.transform(feature_df.values)
            
            # Combine features
            combined_features = np.hstack([scaled_features, tfidf_features])
            
            # Predict
            prediction = self.best_classifier.predict(combined_features)[0]
            probabilities = self.best_classifier.predict_proba(combined_features)[0]
            
            # Create probability dictionary
            prob_dict = dict(zip(self.best_classifier.classes_, probabilities))
            
            return {
                'prediction': prediction,
                'probabilities': prob_dict,
                'confidence': max(probabilities),
                'model_used': self.best_model_name
            }
            
        except Exception as e:
            print(f"❌ Error during prediction: {e}")
            return {
                'prediction': 'irrelevant',
                'probabilities': {'irrelevant': 1.0},
                'confidence': 0.0,
                'model_used': 'error'
            }
    
    def predict_batch(self, resume_data_list):
        """Predict relevance for multiple resumes efficiently."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        results = []
        
        try:
            # Extract features for all resumes
            feature_df = self.extract_advanced_features(resume_data_list)
            
            # Extract texts
            texts = [resume.get('raw_text', '') for resume in resume_data_list]
            
            # TF-IDF features
            tfidf_features = self.tfidf_vectorizer.transform(texts).toarray()
            
            # Scale structured features
            scaled_features = self.scaler.transform(feature_df.values)
            
            # Combine features
            combined_features = np.hstack([scaled_features, tfidf_features])
            
            # Predict
            predictions = self.best_classifier.predict(combined_features)
            probabilities_matrix = self.best_classifier.predict_proba(combined_features)
            
            # Process results
            for i, (pred, probs) in enumerate(zip(predictions, probabilities_matrix)):
                prob_dict = dict(zip(self.best_classifier.classes_, probs))
                
                results.append({
                    'prediction': pred,
                    'probabilities': prob_dict,
                    'confidence': max(probs),
                    'model_used': self.best_model_name
                })
            
        except Exception as e:
            print(f"❌ Error during batch prediction: {e}")
            # Return default results
            for _ in resume_data_list:
                results.append({
                    'prediction': 'irrelevant',
                    'probabilities': {'irrelevant': 1.0},
                    'confidence': 0.0,
                    'model_used': 'error'
                })
        
        return results
    
    def save_model(self, model_path=None):
        """Save trained model and preprocessors."""
        if model_path is None:
            model_path = MODELS_DIR
        
        try:
            os.makedirs(model_path, exist_ok=True)
            
            # Save model components
            joblib.dump(self.best_classifier, os.path.join(model_path, 'best_classifier.pkl'))
            joblib.dump(self.tfidf_vectorizer, os.path.join(model_path, 'tfidf_vectorizer.pkl'))
            joblib.dump(self.scaler, os.path.join(model_path, 'feature_scaler.pkl'))
            
            # Save metadata
            metadata = {
                'model_name': self.best_model_name,
                'feature_names': self.feature_names,
                'is_trained': self.is_trained,
                'classes': list(self.best_classifier.classes_) if self.best_classifier else []
            }
            
            with open(os.path.join(model_path, 'model_metadata.json'), 'w') as f:
                json.dump(metadata, f, indent=2)
            
            print(f"💾 Model saved to {model_path}")
            
        except Exception as e:
            print(f"❌ Error saving model: {e}")
    
    def load_model(self, model_path=None):
        """Load trained model and preprocessors."""
        if model_path is None:
            model_path = MODELS_DIR
        
        try:
            # Load model components
            self.best_classifier = joblib.load(os.path.join(model_path, 'best_classifier.pkl'))
            self.tfidf_vectorizer = joblib.load(os.path.join(model_path, 'tfidf_vectorizer.pkl'))
            self.scaler = joblib.load(os.path.join(model_path, 'feature_scaler.pkl'))
            
            # Load metadata
            with open(os.path.join(model_path, 'model_metadata.json'), 'r') as f:
                metadata = json.load(f)
            
            self.best_model_name = metadata['model_name']
            self.feature_names = metadata['feature_names']
            self.is_trained = metadata['is_trained']
            
            print(f"📂 Model loaded from {model_path}")
            print(f"🤖 Model type: {self.best_model_name}")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise

# Test function
def test_ml_trainer():
    """Test the ML trainer functionality."""
    # Create sample data
    sample_resumes = [
        {
            'filename': 'test1.txt',
            'raw_text': 'Experienced Salesforce Developer with Apex and Lightning skills',
            'skills': ['Apex', 'Lightning'],
            'experience_years': 5,
            'education': ['Bachelor'],
            'email': 'test@example.com',
            'phone': '1234567890'
        }
    ]
    
    sample_labels = [
        {
            'filename': 'test1.txt',
            'label': 'highly_relevant'
        }
    ]
    
    # Save sample labels
    with open('test_labels.json', 'w') as f:
        json.dump(sample_labels, f)
    
    trainer = ResumeMLTrainer()
    feature_df = trainer.extract_advanced_features(sample_resumes)
    
    print("Test ML Trainer:")
    print(f"Features extracted: {feature_df.shape}")
    print(f"Feature columns: {list(feature_df.columns)}")
    
    # Cleanup
    os.remove('test_labels.json')

if __name__ == "__main__":
    test_ml_trainer()
