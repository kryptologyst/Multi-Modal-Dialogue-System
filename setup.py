#!/usr/bin/env python3
"""Setup script for multi-modal dialogue system."""

import os
import sys
import subprocess
import platform


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print(f"❌ Python {version.major}.{version.minor} is not supported.")
        print("Please use Python 3.10 or higher.")
        return False
    print(f"✅ Python {version.major}.{version.minor} is compatible")
    return True


def install_dependencies():
    """Install required dependencies."""
    print("Installing dependencies...")
    
    # Check if pip is available
    try:
        subprocess.run([sys.executable, "-m", "pip", "--version"], check=True, capture_output=True)
    except subprocess.CalledProcessError:
        print("❌ pip is not available. Please install pip first.")
        return False
    
    # Install dependencies
    if os.path.exists("requirements.txt"):
        success = run_command(
            f"{sys.executable} -m pip install -r requirements.txt",
            "Installing dependencies from requirements.txt"
        )
    else:
        print("❌ requirements.txt not found")
        return False
    
    return success


def create_directories():
    """Create necessary directories."""
    print("Creating project directories...")
    
    directories = [
        "data/audio",
        "data/images", 
        "data/text",
        "checkpoints",
        "assets",
        "logs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    return True


def run_tests():
    """Run system tests."""
    print("Running system tests...")
    
    if os.path.exists("test_system.py"):
        success = run_command(
            f"{sys.executable} test_system.py",
            "Running system tests"
        )
    else:
        print("❌ test_system.py not found")
        return False
    
    return success


def main():
    """Main setup function."""
    print("Multi-Modal Dialogue System Setup")
    print("=" * 40)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    if not create_directories():
        print("❌ Failed to create directories")
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Run tests
    if not run_tests():
        print("❌ Tests failed")
        sys.exit(1)
    
    print("\n" + "=" * 40)
    print("🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run the main script: python main.py")
    print("2. Launch the demo: streamlit run demo/streamlit_demo.py")
    print("3. Train a model: python scripts/train.py")
    print("4. Evaluate a model: python scripts/evaluate.py")
    print("\nFor more information, see README.md")


if __name__ == "__main__":
    main()
