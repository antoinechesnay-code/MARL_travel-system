#!/usr/bin/env python3
"""
Test runner for the Travel Recommendation System.
Executes all tests and saves outputs for demonstration.
"""

import os
import sys
import subprocess
from datetime import datetime
from pathlib import Path

def main():
    """Run all tests and generate comprehensive output."""
    print("Starting Travel Recommendation System Test Suite...")
    print("=" * 60)
    
    # Create tests directory if it doesn't exist
    tests_dir = Path("tests")
    tests_dir.mkdir(exist_ok=True)
    
    # Install dependencies if needed
    print("Installing dependencies...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                      check=True, capture_output=True, text=True)
        print("✓ Dependencies installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"⚠ Warning: Could not install dependencies: {e}")
        print("Continuing with existing environment...")
    
    print()
    
    # Run the main test suite
    print("Running comprehensive test suite...")
    try:
        # Run tests and capture output
        result = subprocess.run([sys.executable, "tests/test_system.py"], 
                               capture_output=True, text=True, cwd=".")
        
        print("Test execution completed!")
        print()
        
        # Show test output
        if result.stdout:
            print("Test Output:")
            print("-" * 40)
            print(result.stdout)
        
        if result.stderr:
            print("Test Errors/Warnings:")
            print("-" * 40)
            print(result.stderr)
        
        # Save detailed output
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = tests_dir / f"detailed_test_output_{timestamp}.txt"
        
        with open(output_file, 'w') as f:
            f.write(f"Travel Recommendation System Test Results\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("STDOUT:\n")
            f.write("-" * 30 + "\n")
            f.write(result.stdout or "No stdout output\n")
            f.write("\n")
            
            f.write("STDERR:\n")
            f.write("-" * 30 + "\n")
            f.write(result.stderr or "No stderr output\n")
            f.write("\n")
            
            f.write(f"Return Code: {result.returncode}\n")
        
        print(f"Detailed output saved to: {output_file}")
        
        # Generate summary
        if result.returncode == 0:
            print("\n✓ All tests completed successfully!")
        else:
            print(f"\n⚠ Tests completed with return code: {result.returncode}")
        
    except Exception as e:
        print(f"Error running tests: {e}")
        return 1
    
    # Try to run a quick demo if tests passed
    if result.returncode == 0:
        print("\nRunning quick demonstration...")
        try:
            demo_result = subprocess.run([sys.executable, "-c", """
import sys
from pathlib import Path
sys.path.append('.')

try:
    from config.config_manager import ConfigManager
    config = ConfigManager()
    print("✓ Configuration system working")
    print(f"  Training episodes: {config.get('training.episodes')}")
    print(f"  LLM model: {config.get('llm.model_name')}")
    
    # Quick data check
    import pandas as pd
    food_data = pd.read_csv('data/restaurants.csv')
    print(f"✓ Data loading working - {len(food_data)} restaurants loaded")
    
except Exception as e:
    print(f"✗ Demo failed: {e}")
"""], capture_output=True, text=True)
            
            if demo_result.stdout:
                print(demo_result.stdout)
            if demo_result.stderr:
                print(f"Demo warnings: {demo_result.stderr}")
                
        except Exception as e:
            print(f"Could not run demo: {e}")
    
    return result.returncode

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)