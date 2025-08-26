"""Main execution script for the complete resume screening pipeline."""

import os
import sys
import time
from datetime import datetime
from config import *
from data_generator import create_sample_dataset
from ml_trainer import ResumeMLTrainer
from utils.resume_parser import ResumeParser
from utils.job_matcher import JobMatcher
from utils.data_processor import DataProcessor

def create_job_description():
    """Create sample job description if it doesn't exist."""
    job_description = """
Job Title: Salesforce Developer/Engineer

Company: Tech Solutions Inc.
Location: Bangalore, India
Experience: 2-8 years

Job Description:
We are seeking a skilled Salesforce Developer to join our dynamic team. The ideal candidate will have strong experience in Salesforce development, customization, and integration with a passion for delivering high-quality solutions.

Key Responsibilities:
• Design and develop custom applications on the Salesforce platform using Apex, Visualforce, and Lightning components
• Create and implement Salesforce solutions including workflows, process builder, and flow automation
• Develop custom objects, fields, formulas, validation rules, and triggers based on business requirements
• Build Lightning Web Components and Aura Components for enhanced user experience
• Integrate Salesforce with external systems using REST/SOAP APIs and middleware solutions
• Perform data migration and management using Data Loader, Bulk API, and ETL tools
• Create comprehensive reports, dashboards, and analytics for business insights
• Collaborate with business stakeholders to gather requirements and deliver solutions
• Maintain code quality, documentation, and follow Salesforce best practices
• Provide technical support and troubleshooting for existing Salesforce implementations

Required Skills and Qualifications:
• 2+ years of hands-on Salesforce development experience
• Strong proficiency in Apex programming, SOQL, SOSL, and Salesforce development tools
• Experience with Lightning Framework (Lightning Web Components and Aura Components)
• Knowledge of Salesforce configuration including workflows, process builder, and flow
• Understanding of Salesforce security model, sharing rules, and permission sets
• Experience with version control systems (Git) and deployment tools (Change Sets, Metadata API)
• Knowledge of web technologies: HTML, CSS, JavaScript, and modern frameworks
• Experience with Salesforce integrations and API development
• Strong problem-solving skills and attention to detail
• Excellent communication and collaboration skills

Preferred Qualifications:
• Salesforce certifications (Platform Developer I/II, Administrator, App Builder)
• Experience with Salesforce DX (SFDX) and CLI tools
• Knowledge of CI/CD practices for Salesforce development
• Experience with third-party Salesforce applications and AppExchange
• Understanding of agile development methodologies
• Experience with data modeling and database design
• Knowledge of integration patterns and middleware solutions

Education:
• Bachelor's degree in Computer Science, Information Technology, or related field
• Relevant certifications and continuous learning in Salesforce technologies

What We Offer:
• Competitive salary and benefits package
• Opportunity to work with cutting-edge Salesforce technologies
• Professional development and certification support
• Collaborative and innovative work environment
• Career growth opportunities in a fast-growing company
    """.strip()
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(JOB_DESCRIPTION_PATH), exist_ok=True)
    
    with open(JOB_DESCRIPTION_PATH, 'w', encoding='utf-8') as f:
        f.write(job_description)
    
    return job_description

def print_header():
    """Print application header."""
    print("=" * 80)
    print("🚀 SALESFORCE RESUME SCREENING & ML CLASSIFICATION SYSTEM")
    print("=" * 80)
    print(f"📅 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

def print_section(title, step_num=None):
    """Print section header."""
    if step_num:
        print(f"\n{'='*10} STEP {step_num}: {title.upper()} {'='*10}")
    else:
        print(f"\n{'='*20} {title.upper()} {'='*20}")

def main():
    """Main execution function with comprehensive pipeline."""
    start_time = time.time()
    print_header()
    
    try:
        # Step 1: Setup and Data Generation
        print_section("Environment Setup & Data Generation", 1)
        
        # Create directories
        for directory in [RESUMES_DIR, OUTPUT_DIR, MODELS_DIR]:
            os.makedirs(directory, exist_ok=True)
            print(f"✅ Directory ready: {directory}")
        
        # Create job description
        if not os.path.exists(JOB_DESCRIPTION_PATH):
            print("📝 Creating sample job description...")
            job_description = create_job_description()
            print(f"✅ Job description created: {JOB_DESCRIPTION_PATH}")
        else:
            with open(JOB_DESCRIPTION_PATH, 'r', encoding='utf-8') as f:
                job_description = f.read()
            print(f"✅ Job description loaded: {JOB_DESCRIPTION_PATH}")
        
        # Generate sample dataset if needed
        resume_files = [f for f in os.listdir(RESUMES_DIR) 
                       if f.endswith(('.pdf', '.docx', '.txt'))]
        
        if len(resume_files) < 50:  # Generate if less than 50 resumes
            print("📄 Generating comprehensive sample resume dataset...")
            create_sample_dataset(150)  # Generate 150 resumes
        else:
            print(f"📂 Found {len(resume_files)} existing resume files")
        
        # Refresh file list
        resume_files = [f for f in os.listdir(RESUMES_DIR) 
                       if f.endswith(('.pdf', '.docx', '.txt'))]
        print(f"📊 Total resumes to process: {len(resume_files)}")
        
        # Step 2: Resume Parsing
        print_section("Resume Parsing & Feature Extraction", 2)
        
        parser = ResumeParser()
        parsed_resumes = []
        parsing_errors = []
        
        print("🔍 Processing resumes...")
        for i, filename in enumerate(resume_files, 1):
            file_path = os.path.join(RESUMES_DIR, filename)
            print(f"   [{i:3d}/{len(resume_files)}] Processing: {filename}")
            
            try:
                parsed_data = parser.parse_resume(file_path, SALESFORCE_SKILLS)
                if parsed_data:
                    parsed_resumes.append(parsed_data)
                else:
                    parsing_errors.append(filename)
            except Exception as e:
                print(f"   ❌ Error processing {filename}: {e}")
                parsing_errors.append(filename)
        
        print(f"\n📊 Parsing Results:")
        print(f"   ✅ Successfully parsed: {len(parsed_resumes)}")
        print(f"   ❌ Parsing errors: {len(parsing_errors)}")
        
        if not parsed_resumes:
            print("❌ No resumes could be parsed. Exiting.")
            return
        
        # Step 3: Traditional Scoring
        print_section("Traditional Scoring & Classification", 3)
        
        matcher = JobMatcher(job_description, SALESFORCE_SKILLS, SCORING_WEIGHTS)
        processor = DataProcessor()
        
        print("🎯 Calculating traditional scores...")
        traditional_results = []
        
        for i, resume in enumerate(parsed_resumes, 1):
            if i % 20 == 0:
                print(f"   Processed {i}/{len(parsed_resumes)} resumes...")
            
            try:
                # Calculate scores
                scores = matcher.calculate_overall_score(resume)
                relevance_class = matcher.classify_relevance(scores['overall_score'])
                
                # Combine results
                result = {
                    **resume,
                    'scores': scores,
                    'relevance_class': relevance_class,
                    'top_matching_skills': matcher.get_top_matching_skills(resume.get('skills', []))
                }
                traditional_results.append(result)
                
            except Exception as e:
                print(f"   ❌ Error scoring {resume.get('filename', 'unknown')}: {e}")
        
        print(f"✅ Traditional scoring completed for {len(traditional_results)} resumes")
        
        # Step 4: Machine Learning Training & Prediction
        print_section("Machine Learning Training & Prediction", 4)
        
        trainer = ResumeMLTrainer()
        ml_results = traditional_results.copy()  # Start with traditional results
        
        # Check if we have labels for training
        if os.path.exists(LABELS_PATH):
            try:
                print("🤖 Training machine learning models...")
                training_results = trainer.train(parsed_resumes, LABELS_PATH)
                
                # Save model
                trainer.save_model()
                
                print("🎯 Making ML predictions...")
                ml_predictions = trainer.predict_batch(parsed_resumes)
                
                # Add ML predictions to results
                for i, (result, ml_pred) in enumerate(zip(ml_results, ml_predictions)):
                    result.update({
                        'ml_prediction': ml_pred['prediction'],
                        'ml_confidence': ml_pred['confidence'],
                        'ml_probabilities': ml_pred['probabilities'],
                        'ml_model_used': ml_pred['model_used']
                    })
                
                print(f"✅ ML predictions completed")
                print(f"🤖 Best model used: {trainer.best_model_name}")
                
            except Exception as e:
                print(f"❌ ML training/prediction failed: {e}")
                print("   Continuing with traditional scoring only...")
        else:
            print("⚠️  No training labels found. Using traditional scoring only.")
        
        # Step 5: Results Analysis & Export
        print_section("Results Analysis & Export", 5)
        
        # Calculate comprehensive statistics
        stats = processor.calculate_statistics(ml_results)
        
        # Get top candidates (multiple sorting methods)
        top_traditional = processor.get_top_candidates(ml_results, 20, 'overall_score')
        
        top_ml = []
        if any('ml_confidence' in r for r in ml_results):
            top_ml = processor.get_top_candidates(ml_results, 20, 'ml_confidence')
        
        # Save all results
        print("💾 Saving results...")
        
        # Main results
        results_file = os.path.join(OUTPUT_DIR, 'complete_results.json')
        processor.save_results(ml_results, results_file)
        
        # CSV export
        csv_file = os.path.join(OUTPUT_DIR, 'resume_analysis.csv')
        processor.save_to_csv(ml_results, csv_file)
        
        # Summary report
        summary_file = os.path.join(OUTPUT_DIR, 'analysis_summary.json')
        processor.save_summary_report(ml_results, summary_file)
        
        # HR-friendly Excel
        excel_file = os.path.join(OUTPUT_DIR, 'hr_resume_analysis.xlsx')
        processor.export_for_hr(ml_results, excel_file)
        
        # Step 6: Results Summary
        print_section("Results Summary")
        
        execution_time = time.time() - start_time
        
        print(f"📊 PROCESSING SUMMARY:")
        print(f"   • Total resumes processed: {len(ml_results)}")
        print(f"   • Average experience: {stats['avg_experience']:.1f} years")
        print(f"   • Average overall score: {stats['avg_overall_score']:.3f}")
        print(f"   • Average skills per resume: {stats['avg_skills_count']:.1f}")
        print(f"   • Processing time: {execution_time:.2f} seconds")
        
        print(f"\n🎯 RELEVANCE DISTRIBUTION:")
        for relevance, count in stats['relevance_distribution'].items():
            percentage = (count / len(ml_results)) * 100
            print(f"   • {relevance}: {count} ({percentage:.1f}%)")
        
        print(f"\n🏅 TOP 10 SKILLS FOUND:")
        for skill, count in stats['skill_distribution'].most_common(10):
            print(f"   • {skill}: {count} candidates")
        
        print(f"\n🏆 TOP 10 CANDIDATES (Traditional Scoring):")
        for i, candidate in enumerate(top_traditional[:10], 1):
            name = candidate.get('name', 'Unknown')
            score = candidate.get('scores', {}).get('overall_score', 0)
            relevance = candidate.get('relevance_class', 'Unknown')
            exp = candidate.get('experience_years', 0)
            print(f"   {i:2d}. {name:<20} | Score: {score:.3f} | {relevance:<15} | {exp} yrs exp")
        
        if top_ml:
            print(f"\n🤖 TOP 10 CANDIDATES (ML Prediction):")
            for i, candidate in enumerate(top_ml[:10], 1):
                name = candidate.get('name', 'Unknown')
                ml_pred = candidate.get('ml_prediction', 'Unknown')
                ml_conf = candidate.get('ml_confidence', 0)
                exp = candidate.get('experience_years', 0)
                print(f"   {i:2d}. {name:<20} | Pred: {ml_pred:<15} | Conf: {ml_conf:.3f} | {exp} yrs exp")
        
        print(f"\n📁 OUTPUT FILES GENERATED:")
        print(f"   • Complete results: {results_file}")
        print(f"   • CSV analysis: {csv_file}")
        print(f"   • Summary report: {summary_file}")
        print(f"   • HR Excel file: {excel_file}")
        
        if trainer.is_trained:
            print(f"   • Trained ML model: {MODELS_DIR}")
        
        print(f"\n🎯 NEXT STEPS:")
        print(f"   1. Review results in: {excel_file}")
        print(f"   2. Run dashboard: streamlit run dashboard.py")
        print(f"   3. Customize scoring weights in config.py if needed")
        
        print(f"\n✅ PROCESSING COMPLETED SUCCESSFULLY!")
        print(f"⏱️  Total execution time: {execution_time:.2f} seconds")
        
    except KeyboardInterrupt:
        print(f"\n⚠️  Process interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error during processing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def run_quick_test():
    """Run a quick test with minimal data."""
    print("🧪 Running Quick Test Mode...")
    
    # Generate only 10 resumes for quick testing
    create_sample_dataset(10)
    
    # Run main process
    main()

if __name__ == "__main__":
    # Check for test mode
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        run_quick_test()
    else:
        main()
