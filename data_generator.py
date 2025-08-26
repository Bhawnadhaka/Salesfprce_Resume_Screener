"""Generate comprehensive sample resume dataset."""

import os
import random
import json
from faker import Faker
from config import RESUMES_DIR, LABELS_PATH

fake = Faker()

class ResumeDataGenerator:
    def __init__(self):
        self.salesforce_skills = [
            'Apex', 'Visualforce', 'Lightning Web Components', 'SOQL', 'SOSL', 
            'Workflow Rules', 'Process Builder', 'Flow', 'Triggers', 'Custom Objects',
            'Validation Rules', 'Formula Fields', 'Reports', 'Dashboards',
            'Data Loader', 'Sandbox', 'Change Sets', 'REST API', 'SOAP API',
            'Lightning Framework', 'Aura Components', 'Metadata API', 'SFDX CLI'
        ]
        
        self.general_skills = [
            'Java', 'Python', 'JavaScript', 'HTML', 'CSS', 'SQL', 'Git',
            'Agile', 'Scrum', 'Project Management', 'Communication', 'Teamwork'
        ]
        
        self.certifications = [
            'Salesforce Certified Administrator',
            'Salesforce Certified Platform Developer I',
            'Salesforce Certified Platform Developer II',
            'Salesforce Certified App Builder',
            'Salesforce Certified Advanced Administrator',
            'Salesforce Certified System Architect',
            'Salesforce Certified Technical Architect'
        ]
        
        self.companies = [
            'Accenture', 'Deloitte', 'IBM', 'Cognizant', 'TCS', 'Infosys',
            'Wipro', 'Tech Mahindra', 'Capgemini', 'HCL Technologies',
            'Salesforce', 'Microsoft', 'Oracle', 'Amazon'
        ]
        
        self.cities = [
            'Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Hyderabad', 'Pune',
            'Kolkata', 'Ahmedabad', 'Jaipur', 'Lucknow', 'Kochi', 'Indore'
        ]
    
    def generate_salesforce_expert_resume(self):
        """Generate resume for experienced Salesforce professional."""
        name = fake.name()
        email = f"{name.lower().replace(' ', '.')}.{random.randint(1,99)}@email.com"
        phone = f"+91-{random.randint(70000,99999)}{random.randint(10000,99999)}"
        city = random.choice(self.cities)
        experience_years = random.randint(4, 12)
        
        # High Salesforce skills (8-15 skills)
        skills = random.sample(self.salesforce_skills, random.randint(8, 15))
        skills.extend(random.sample(self.general_skills, random.randint(3, 5)))
        
        # Multiple certifications (2-5)
        certs = random.sample(self.certifications, random.randint(2, 5))
        
        # Generate detailed work experience
        company1 = random.choice(self.companies)
        company2 = random.choice([c for c in self.companies if c != company1])
        
        resume_content = f"""
{name}
Email: {email}
Phone: {phone}
Location: {city}, India

PROFESSIONAL SUMMARY
Senior Salesforce Developer with {experience_years} years of comprehensive experience in designing, 
developing, and implementing scalable Salesforce solutions. Expertise in custom development, 
system integration, and platform optimization for enterprise clients across various industries.

WORK EXPERIENCE

Senior Salesforce Developer | {company1} | {2024-experience_years//2}-2024
• Architected and developed complex Apex classes, triggers, and batch processes for business automation
• Built responsive Lightning Web Components and Aura Components for enhanced user experience
• Implemented comprehensive REST/SOAP API integrations with external systems including ERP and CRM platforms
• Designed and optimized SOQL queries for large-scale data operations (1M+ records)
• Led data migration projects using Data Loader, Bulk API, and custom ETL processes
• Mentored team of {random.randint(2,6)} junior developers and conducted regular code reviews
• Collaborated with business stakeholders to gather requirements and deliver solutions on time

Salesforce Developer | {company2} | {2024-experience_years}-{2024-experience_years//2}
• Developed custom objects, fields, page layouts, and record types based on business requirements
• Created dynamic Visualforce pages with custom controllers and extensions
• Implemented Process Builder, Flow, and Workflow solutions for business process automation
• Built comprehensive reports, dashboards, and analytics for executive leadership
• Managed user permissions, profiles, permission sets, and security configurations
• Performed regular platform maintenance, monitoring, and performance optimization

TECHNICAL SKILLS
Salesforce Technologies: {', '.join(skills[:len(skills)//2])}
Programming & Tools: {', '.join(skills[len(skills)//2:])}

CERTIFICATIONS
{chr(10).join([f'• {cert}' for cert in certs])}

EDUCATION
Bachelor of Technology in Computer Science Engineering
Graduated: {random.randint(2008, 2020)}

ACHIEVEMENTS
• Delivered {random.randint(10,25)}+ successful Salesforce projects with 98% client satisfaction
• Reduced manual processing time by {random.randint(40,70)}% through automation solutions
• Led migration of {random.randint(50000,200000)} records with zero data loss
        """.strip()
        
        return {
            'content': resume_content,
            'label': 'highly_relevant',
            'experience_years': experience_years,
            'skills_count': len(skills),
            'cert_count': len(certs),
            'location': city
        }
    
    def generate_salesforce_beginner_resume(self):
        """Generate resume for Salesforce beginner/admin."""
        name = fake.name()
        email = f"{name.lower().replace(' ', '.')}.{random.randint(1,99)}@email.com"
        phone = f"+91-{random.randint(70000,99999)}{random.randint(10000,99999)}"
        city = random.choice(self.cities)
        experience_years = random.randint(0, 3)
        
        # Limited Salesforce skills (3-8 skills)
        basic_sf_skills = ['Salesforce', 'Reports', 'Dashboards', 'Workflow Rules', 
                          'Process Builder', 'Data Loader', 'Custom Objects', 'Validation Rules']
        skills = random.sample(basic_sf_skills, random.randint(3, 6))
        skills.extend(random.sample(self.general_skills, random.randint(4, 6)))
        
        # Basic certifications (0-2)
        certs = random.sample(self.certifications[:3], random.randint(0, 2))
        
        company = random.choice(self.companies)
        
        resume_content = f"""
{name}
Email: {email}
Phone: {phone}
Location: {city}, India

PROFESSIONAL SUMMARY
{"Motivated Salesforce professional" if experience_years > 0 else "Recent graduate"} with {experience_years} year{'s' if experience_years != 1 else ''} of experience 
in Salesforce administration and configuration. Passionate about learning and implementing 
Salesforce best practices to drive business efficiency.

WORK EXPERIENCE

{"Salesforce Administrator" if experience_years > 1 else "Junior Salesforce Developer" if experience_years > 0 else "Intern - Salesforce"} | {company} | {"2022-2024" if experience_years > 1 else "2023-2024" if experience_years > 0 else "2024 (6 months)"}
{"• Managed user accounts, profiles, and permission sets for organization of 200+ users" if experience_years > 1 else ""}
• {"Configured" if experience_years > 0 else "Assisted in configuring"} custom objects, fields, and page layouts
• Created and maintained reports and dashboards for sales and management teams
• {"Implemented" if experience_years > 1 else "Supported"} basic workflow rules and process builder automation
• Performed data imports, exports, and cleanup activities using Data Loader
• {"Provided user training and support for Salesforce adoption" if experience_years > 1 else ""}
• {"Documented business processes and created user guides" if experience_years > 0 else ""}

{f'''
ACADEMIC PROJECTS (if applicable)
• Built a custom Salesforce application for student management system
• Created automated workflows for leave management process
• Developed reports and dashboards for academic performance tracking
''' if experience_years <= 1 else ""}

TECHNICAL SKILLS
{', '.join(skills)}

{f'''CERTIFICATIONS
{chr(10).join([f'• {cert}' for cert in certs])}
''' if certs else ""}

EDUCATION
Bachelor of Technology in {"Computer Science" if random.random() > 0.5 else "Information Technology"}
Graduated: {random.randint(2020, 2024)}
        """.strip()
        
        return {
            'content': resume_content,
            'label': 'moderate',
            'experience_years': experience_years,
            'skills_count': len(skills),
            'cert_count': len(certs),
            'location': city
        }
    
    def generate_irrelevant_resume(self):
        """Generate resume for non-Salesforce professional."""
        name = fake.name()
        email = f"{name.lower().replace(' ', '.')}.{random.randint(1,99)}@email.com"
        phone = f"+91-{random.randint(70000,99999)}{random.randint(10000,99999)}"
        city = random.choice(self.cities)
        experience_years = random.randint(1, 8)
        
        # Non-Salesforce skills
        tech_skills = [
            'React', 'Angular', 'Node.js', 'MongoDB', 'Docker', 'Kubernetes', 
            'AWS', 'Azure', 'Spring Boot', 'Django', 'Flask', 'PostgreSQL',
            'MySQL', 'Redis', 'Elasticsearch', 'Microservices', 'GraphQL'
        ]
        
        skills = random.sample(self.general_skills, random.randint(4, 6))
        skills.extend(random.sample(tech_skills, random.randint(5, 8)))
        
        job_titles = [
            'Software Engineer', 'Full Stack Developer', 'Backend Developer',
            'Frontend Developer', 'Data Analyst', 'Product Manager', 
            'DevOps Engineer', 'System Administrator'
        ]
        
        current_title = random.choice(job_titles)
        company = random.choice(self.companies)
        
        resume_content = f"""
{name}
Email: {email}
Phone: {phone}
Location: {city}, India

PROFESSIONAL SUMMARY
Experienced {current_title} with {experience_years} years of expertise in software development, 
system design, and project delivery. Passionate about building scalable applications and 
working with cutting-edge technologies.

WORK EXPERIENCE

{current_title} | {company} | {2024-experience_years}-2024
• Developed and maintained web applications using modern frameworks and technologies
• Built RESTful APIs and microservices architecture for scalable backend systems
• Implemented responsive frontend interfaces with excellent user experience
• Collaborated with cross-functional teams including designers, product managers, and QA
• Participated in code reviews, testing, and deployment processes
• Optimized application performance and database queries for improved efficiency
• Mentored junior developers and contributed to technical documentation

{f'''
Software Developer | {random.choice([c for c in self.companies if c != company])} | {2024-experience_years-2}-{2024-experience_years}
• Developed web applications using various programming languages and frameworks
• Worked on database design, optimization, and data migration projects
• Implemented automated testing and continuous integration processes
• Collaborated with business stakeholders to understand and deliver requirements
''' if experience_years > 3 else ""}

TECHNICAL SKILLS
{', '.join(skills)}

EDUCATION
Bachelor of Engineering in Computer Science
Graduated: {random.randint(2015, 2023)}

PROJECTS
• Built e-commerce platform with payment gateway integration
• Developed real-time chat application using WebSocket technology
• Created data analytics dashboard for business intelligence
        """.strip()
        
        return {
            'content': resume_content,
            'label': 'irrelevant',
            'experience_years': experience_years,
            'skills_count': len(skills),
            'cert_count': 0,
            'location': city
        }
    
    def generate_dataset(self, total_resumes=150):
        """Generate complete labeled dataset."""
        dataset = []
        
        # Distribution: 20% highly relevant, 40% moderate, 40% irrelevant
        highly_relevant = max(1, total_resumes // 5)  # 20%
        moderate = max(1, int(total_resumes * 0.4))    # 40% 
        irrelevant = total_resumes - highly_relevant - moderate  # Remaining
        
        print(f"Generating {total_resumes} resumes:")
        print(f"  • {highly_relevant} Salesforce Experts (Highly Relevant)")
        print(f"  • {moderate} Salesforce Beginners (Moderate)")
        print(f"  • {irrelevant} Non-Salesforce (Irrelevant)")
        
        # Generate expert resumes
        for i in range(highly_relevant):
            resume = self.generate_salesforce_expert_resume()
            resume['filename'] = f'sf_expert_{i+1:03d}.txt'
            dataset.append(resume)
        
        # Generate beginner/moderate resumes  
        for i in range(moderate):
            resume = self.generate_salesforce_beginner_resume()
            resume['filename'] = f'sf_beginner_{i+1:03d}.txt'
            dataset.append(resume)
        
        # Generate irrelevant resumes
        for i in range(irrelevant):
            resume = self.generate_irrelevant_resume()
            resume['filename'] = f'other_tech_{i+1:03d}.txt'
            dataset.append(resume)
        
        # Shuffle dataset to randomize order
        random.shuffle(dataset)
        
        return dataset

def create_sample_dataset(num_resumes=150):
    """Create and save sample dataset with labels."""
    print("🎯 Generating Sample Resume Dataset...")
    print("=" * 50)
    
    generator = ResumeDataGenerator()
    dataset = generator.generate_dataset(num_resumes)
    
    # Ensure directories exist
    os.makedirs(RESUMES_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(LABELS_PATH), exist_ok=True)
    
    labels = []
    created_files = 0
    
    for resume in dataset:
        try:
            # Save resume file
            file_path = os.path.join(RESUMES_DIR, resume['filename'])
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(resume['content'])
            created_files += 1
            
            # Prepare label data
            labels.append({
                'filename': resume['filename'],
                'label': resume['label'],
                'experience_years': resume['experience_years'],
                'skills_count': resume['skills_count'],
                'cert_count': resume['cert_count'],
                'location': resume.get('location', 'Unknown')
            })
            
        except Exception as e:
            print(f"❌ Error creating {resume['filename']}: {e}")
    
    # Save labels for ML training
    try:
        with open(LABELS_PATH, 'w', encoding='utf-8') as f:
            json.dump(labels, f, indent=2)
        print(f"✅ Labels saved to {LABELS_PATH}")
    except Exception as e:
        print(f"❌ Error saving labels: {e}")
    
    # Print summary
    label_counts = {}
    for label in labels:
        label_counts[label['label']] = label_counts.get(label['label'], 0) + 1
    
    print(f"\n📊 Dataset Summary:")
    print(f"  • Total files created: {created_files}")
    for label_type, count in label_counts.items():
        print(f"  • {label_type}: {count} resumes")
    
    print(f"\n💾 Files saved in: {RESUMES_DIR}")
    print(f"📋 Labels saved in: {LABELS_PATH}")
    
    return dataset

if __name__ == "__main__":
    create_sample_dataset(150)
