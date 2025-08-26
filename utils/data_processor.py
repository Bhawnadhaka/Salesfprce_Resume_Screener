"""Data processing utilities for resume analysis and results management."""

import pandas as pd
import json
import os
from collections import Counter
import numpy as np

class DataProcessor:
    def __init__(self):
        self.processed_data = None
        
    def create_results_dataframe(self, results):
        """Create a comprehensive pandas DataFrame from results."""
        if not results:
            return pd.DataFrame()
            
        df_data = []
        
        for result in results:
            try:
                # Extract scores safely
                scores = result.get('scores', {})
                
                row = {
                    'filename': result.get('filename', 'unknown'),
                    'name': result.get('name', 'Unknown'),
                    'email': result.get('email', 'Not found'),
                    'phone': result.get('phone', 'Not found'),
                    'location': result.get('location', 'Unknown'),
                    'experience_years': result.get('experience_years', 0),
                    'skills_count': len(result.get('skills', [])),
                    'education_count': len(result.get('education', [])),
                    'text_length': result.get('text_length', 0),
                    'word_count': result.get('word_count', 0),
                    
                    # Scoring components
                    'overall_score': scores.get('overall_score', 0.0),
                    'tfidf_score': scores.get('tfidf_score', 0.0),
                    'skills_score': scores.get('skills_score', 0.0),
                    'experience_score': scores.get('experience_score', 0.0),
                    'certification_score': scores.get('certification_score', 0.0),
                    'education_score': scores.get('education_score', 0.0),
                    'keyword_density_score': scores.get('keyword_density_score', 0.0),
                    
                    # Classifications
                    'relevance_class': result.get('relevance_class', 'Unknown'),
                    'experience_level': self.categorize_experience(result.get('experience_years', 0)),
                    
                    # ML predictions (if available)
                    'ml_prediction': result.get('ml_prediction', None),
                    'ml_confidence': result.get('ml_confidence', 0.0),
                    
                    # Detailed information
                    'skills': ', '.join(result.get('skills', [])),
                    'education': ', '.join(result.get('education', [])),
                    'top_skills': ', '.join(result.get('skills', [])[:5])  # Top 5 skills
                }
                
                # Add ML probability scores if available
                ml_probs = result.get('ml_probabilities', {})
                if ml_probs:
                    row['ml_prob_highly_relevant'] = ml_probs.get('highly_relevant', 0.0)
                    row['ml_prob_moderate'] = ml_probs.get('moderate', 0.0)
                    row['ml_prob_irrelevant'] = ml_probs.get('irrelevant', 0.0)
                
                df_data.append(row)
                
            except Exception as e:
                print(f"❌ Error processing result for {result.get('filename', 'unknown')}: {e}")
                continue
        
        df = pd.DataFrame(df_data)
        self.processed_data = df
        return df
    
    def categorize_experience(self, years):
        """Categorize experience level based on years."""
        if years <= 2:
            return 'Junior (0-2 years)'
        elif years <= 5:
            return 'Mid-level (2-5 years)'
        else:
            return 'Senior (5+ years)'
    
    def get_top_candidates(self, results, n=20, sort_by='overall_score'):
        """Get top N candidates based on specified scoring method."""
        if not results:
            return []
            
        # Sort by the specified score
        try:
            if sort_by == 'ml_confidence' and any('ml_confidence' in r for r in results):
                sorted_results = sorted(
                    results, 
                    key=lambda x: x.get('ml_confidence', 0), 
                    reverse=True
                )
            elif sort_by == 'ml_prob_highly_relevant':
                sorted_results = sorted(
                    results,
                    key=lambda x: x.get('ml_probabilities', {}).get('highly_relevant', 0),
                    reverse=True
                )
            else:
                sorted_results = sorted(
                    results, 
                    key=lambda x: x.get('scores', {}).get(sort_by, 0), 
                    reverse=True
                )
            
            return sorted_results[:n]
            
        except Exception as e:
            print(f"❌ Error sorting candidates: {e}")
            return results[:n]  # Return first n if sorting fails
    
    def get_skill_distribution(self, results):
        """Get skill distribution across all resumes."""
        all_skills = []
        
        for result in results:
            skills = result.get('skills', [])
            all_skills.extend([skill.strip().lower() for skill in skills if skill.strip()])
        
        return Counter(all_skills)
    
    def get_experience_distribution(self, results):
        """Get experience level distribution."""
        experience_levels = []
        
        for result in results:
            years = result.get('experience_years', 0)
            experience_levels.append(self.categorize_experience(years))
        
        return Counter(experience_levels)
    
    def get_location_distribution(self, results):
        """Get location distribution of candidates."""
        locations = []
        
        for result in results:
            location = result.get('location', 'Unknown')
            if location and location != 'Unknown':
                locations.append(location.title())
        
        return Counter(locations)
    
    def get_relevance_distribution(self, results):
        """Get relevance class distribution."""
        relevance_classes = []
        
        for result in results:
            relevance = result.get('relevance_class', 'Unknown')
            relevance_classes.append(relevance)
        
        return Counter(relevance_classes)
    
    def calculate_statistics(self, results):
        """Calculate comprehensive statistics from results."""
        if not results:
            return {}
        
        df = self.create_results_dataframe(results)
        
        stats = {
            'total_resumes': len(results),
            'avg_experience': df['experience_years'].mean(),
            'avg_overall_score': df['overall_score'].mean(),
            'avg_skills_count': df['skills_count'].mean(),
            'skill_distribution': self.get_skill_distribution(results),
            'experience_distribution': self.get_experience_distribution(results),
            'location_distribution': self.get_location_distribution(results),
            'relevance_distribution': self.get_relevance_distribution(results),
            'score_quartiles': {
                '25th': df['overall_score'].quantile(0.25),
                '50th': df['overall_score'].quantile(0.50),
                '75th': df['overall_score'].quantile(0.75),
                '95th': df['overall_score'].quantile(0.95)
            }
        }
        
        return stats
    
    def save_results(self, results, output_path):
        """Save results to JSON file with proper formatting."""
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Convert numpy types to Python types for JSON serialization
            def convert_numpy_types(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            # Clean results for JSON serialization
            cleaned_results = []
            for result in results:
                cleaned_result = {}
                for key, value in result.items():
                    cleaned_result[key] = convert_numpy_types(value)
                cleaned_results.append(cleaned_result)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(cleaned_results, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Results saved to {output_path}")
            
        except Exception as e:
            print(f"❌ Error saving results: {e}")
    
    def save_to_csv(self, results, output_path):
        """Save results to CSV file."""
        try:
            df = self.create_results_dataframe(results)
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            df.to_csv(output_path, index=False, encoding='utf-8')
            print(f"✅ CSV saved to {output_path}")
            
        except Exception as e:
            print(f"❌ Error saving CSV: {e}")
    
    def save_summary_report(self, results, output_path):
        """Save a summary report of the analysis."""
        try:
            stats = self.calculate_statistics(results)
            top_candidates = self.get_top_candidates(results, 10)
            
            report = {
                'analysis_summary': {
                    'total_resumes_processed': stats['total_resumes'],
                    'average_experience_years': round(stats['avg_experience'], 2),
                    'average_overall_score': round(stats['avg_overall_score'], 3),
                    'average_skills_per_resume': round(stats['avg_skills_count'], 1)
                },
                'score_distribution': {
                    '25th_percentile': round(stats['score_quartiles']['25th'], 3),
                    'median': round(stats['score_quartiles']['50th'], 3),
                    '75th_percentile': round(stats['score_quartiles']['75th'], 3),
                    '95th_percentile': round(stats['score_quartiles']['95th'], 3)
                },
                'relevance_breakdown': dict(stats['relevance_distribution']),
                'experience_breakdown': dict(stats['experience_distribution']),
                'top_10_skills': dict(stats['skill_distribution'].most_common(10)),
                'location_breakdown': dict(stats['location_distribution'].most_common(10)),
                'top_10_candidates': [
                    {
                        'rank': i + 1,
                        'name': candidate.get('name', 'Unknown'),
                        'email': candidate.get('email', 'Not found'),
                        'experience_years': candidate.get('experience_years', 0),
                        'overall_score': round(candidate.get('scores', {}).get('overall_score', 0), 3),
                        'relevance_class': candidate.get('relevance_class', 'Unknown'),
                        'top_skills': candidate.get('skills', [])[:3]
                    }
                    for i, candidate in enumerate(top_candidates)
                ]
            }
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Summary report saved to {output_path}")
            
        except Exception as e:
            print(f"❌ Error saving summary report: {e}")
    
    def export_for_hr(self, results, output_path):
        """Export HR-friendly Excel file with formatted data."""
        try:
            df = self.create_results_dataframe(results)
            
            # Select and rename columns for HR
            hr_columns = {
                'name': 'Candidate Name',
                'email': 'Email Address', 
                'phone': 'Phone Number',
                'location': 'Location',
                'experience_years': 'Years of Experience',
                'experience_level': 'Experience Level',
                'overall_score': 'Overall Score',
                'relevance_class': 'Relevance',
                'skills_count': 'Number of Skills',
                'top_skills': 'Key Skills',
                'education': 'Education'
            }
            
            hr_df = df[list(hr_columns.keys())].copy()
            hr_df = hr_df.rename(columns=hr_columns)
            
            # Sort by overall score
            hr_df = hr_df.sort_values('Overall Score', ascending=False)
            
            # Round numeric columns
            hr_df['Overall Score'] = hr_df['Overall Score'].round(3)
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Save to Excel with formatting
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                hr_df.to_excel(writer, sheet_name='Resume Analysis', index=False)
                
                # Get workbook and worksheet
                workbook = writer.book
                worksheet = writer.sheets['Resume Analysis']
                
                # Auto-adjust column widths
                for column in worksheet.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except:
                            pass
                    adjusted_width = min(max_length + 2, 50)
                    worksheet.column_dimensions[column_letter].width = adjusted_width
            
            print(f"✅ HR Excel file saved to {output_path}")
            
        except Exception as e:
            print(f"❌ Error creating HR Excel file: {e}")

# Test function
def test_data_processor():
    """Test the data processor functionality."""
    sample_results = [
        {
            'filename': 'test1.txt',
            'name': 'John Doe',
            'email': 'john@example.com',
            'experience_years': 5,
            'skills': ['Apex', 'Lightning'],
            'scores': {'overall_score': 0.85},
            'relevance_class': 'Highly Relevant'
        },
        {
            'filename': 'test2.txt', 
            'name': 'Jane Smith',
            'email': 'jane@example.com',
            'experience_years': 2,
            'skills': ['Salesforce'],
            'scores': {'overall_score': 0.65},
            'relevance_class': 'Moderate'
        }
    ]
    
    processor = DataProcessor()
    df = processor.create_results_dataframe(sample_results)
    stats = processor.calculate_statistics(sample_results)
    
    print("Test Data Processor:")
    print(f"DataFrame shape: {df.shape}")
    print(f"Average score: {stats['avg_overall_score']:.3f}")
    print(f"Skill distribution: {dict(stats['skill_distribution'])}")

if __name__ == "__main__":
    test_data_processor()
