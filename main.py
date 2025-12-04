"""
CarbonInsight - CO2 Emission Predictor
Main entry point for the application
"""
import subprocess
import sys


def main():
    """Launch the Streamlit application"""
    print("🌍 Starting CarbonInsight - CO2 Emission Predictor...")
    print("📊 Launching Streamlit application...")
    
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
    except KeyboardInterrupt:
        print("\n✅ Application stopped by user")
    except Exception as e:
        print(f"❌ Error starting application: {e}")
        print("\nAlternatively, run: streamlit run app.py")


if __name__ == "__main__":
    main()
