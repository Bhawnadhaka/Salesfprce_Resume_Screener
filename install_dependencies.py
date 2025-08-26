"""Automatic dependency installation script."""

import subprocess
import sys
import os

def install_package(package):
    """Install a package using pip."""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ Failed to install {package}")
        return False

def download_nltk_data():
    """Download required NLTK data."""
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        print("✅ NLTK data downloaded")
    except Exception as e:
        print(f"❌ Error downloading NLTK data: {e}")

def download_spacy_model():
    """Download spaCy English model."""
    try:
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        print("✅ spaCy English model downloaded")
    except subprocess.CalledProcessError:
        print("❌ Failed to download spaCy model")

def main():
    """Main installation function."""
    print("🚀 Installing Salesforce Resume Screener Dependencies...")
    print("=" * 60)
    
    # Install packages from requirements.txt
    if os.path.exists('requirements.txt'):
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("✅ All packages from requirements.txt installed")
        except subprocess.CalledProcessError:
            print("❌ Failed to install some packages from requirements.txt")
    
    # Download additional data
    print("\n📥 Downloading additional data...")
    download_nltk_data()
    download_spacy_model()
    
    print("\n🎉 Installation complete!")
    print("Now you can run: python main.py")

if __name__ == "__main__":
    main()
