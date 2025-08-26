"""Configuration settings for the resume screening system."""

import os

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESUMES_DIR = os.path.join(BASE_DIR, 'data', 'resumes')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
JOB_DESCRIPTION_PATH = os.path.join(BASE_DIR, 'data', 'job_description.txt')
LABELS_PATH = os.path.join(BASE_DIR, 'data', 'labels.json')

# Create directories if they don't exist
for directory in [RESUMES_DIR, OUTPUT_DIR, MODELS_DIR, os.path.dirname(JOB_DESCRIPTION_PATH)]:
    os.makedirs(directory, exist_ok=True)

# Salesforce-specific skills and keywords
SALESFORCE_SKILLS = {
    'core_platform': [
        'salesforce', 'apex', 'visualforce', 'lightning', 'soql', 'sosl',
        'workflow', 'process builder', 'flow', 'formula fields', 'validation rules',
        'triggers', 'batch apex', 'future methods', 'queueable', 'scheduled apex'
    ],
    'integration': [
        'rest api', 'soap api', 'integration', 'data loader', 'workbench',
        'mulesoft', 'heroku', 'external objects', 'platform events'
    ],
    'tools': [
        'visual studio code', 'developer console', 'sandbox', 'change sets',
        'metadata api', 'cli', 'sfdx', 'git', 'jenkins', 'copado'
    ],
    'certifications': [
        'platform developer', 'administrator', 'advanced administrator',
        'app builder', 'system architect', 'technical architect',
        'platform app builder', 'sales cloud consultant', 'service cloud consultant'
    ]
}

# Experience level mapping
EXPERIENCE_WEIGHTS = {
    'junior': (0, 2),
    'mid': (2, 5),
    'senior': (5, float('inf'))
}

# Scoring weights
SCORING_WEIGHTS = {
    'skills_match': 0.4,
    'experience': 0.3,
    'certifications': 0.2,
    'education': 0.1
}

# ML Model settings
ML_SETTINGS = {
    'test_size': 0.2,
    'random_state': 42,
    'n_estimators': 100,
    'max_features_tfidf': 1000
}
