# 🌍 CarbonInsight - CO2 Emission Predictor

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50.0+-red.svg)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20.0+-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**CarbonInsight** is an advanced AI-powered web application that predicts CO2 emissions using deep learning (LSTM neural networks). It provides comprehensive environmental insights, sector-wise breakdowns, and actionable recommendations for sustainability.

![CarbonInsight Banner](https://img.shields.io/badge/AI-Powered-brightgreen?style=for-the-badge)

## ✨ Features

### 🤖 AI-Powered Predictions
- **LSTM Neural Networks**: Deep learning models trained on historical emission data (2000-2023)
- **Future Forecasting**: Predicts CO2 emissions for 2024-2026
- **Country-Specific Models**: Individual models for 10 major countries

### 📊 Comprehensive Analytics
- **Historical Trends**: Interactive visualizations of emission patterns over 24 years
- **Sector-Wise Breakdown**: Analyze emissions by Transportation, Industry, and Energy sectors
- **Key Statistics**: Real-time metrics including averages, peaks, and trend analysis

### 🎯 Policy Impact Simulator
- **Interactive Scenarios**: Model the impact of different policy interventions
- **Multi-Factor Analysis**: Simulate effects of EV adoption, renewable energy, carbon taxes, and more
- **Projected Outcomes**: Visualize potential emission reductions by 2030

### 📄 Report Generation
- **PDF Reports**: Generate comprehensive country-specific emission reports
- **Professional Formatting**: Includes statistics, insights, and recommendations
- **Export Functionality**: Download reports for presentations and analysis

### 🎨 Premium UI/UX
- **Nature-Inspired Design**: Beautiful gradients and color schemes
- **Responsive Layout**: Works seamlessly on desktop and mobile
- **Interactive Charts**: Powered by Plotly for dynamic data visualization

## 🚀 Quick Start

### Prerequisites

- Python 3.11 or higher
- pip or uv package manager

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/CarbonInsight.git
cd CarbonInsight
```

2. **Install dependencies**

Using pip:
```bash
pip install -r requirements.txt
```

Or using uv:
```bash
uv pip install -e .
```

3. **Generate data and train models** (if not already present)
```bash
python data_generator.py
python sector_data_generator.py
python train_model.py
```

4. **Run the application**
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📁 Project Structure

```
CarbonInsight/
├── app.py                          # Main Streamlit application
├── train_model.py                  # LSTM model training script
├── data_generator.py               # Historical CO2 data generator
├── sector_data_generator.py        # Sector-wise data generator
├── pdf_generator.py                # PDF report generation
├── pyproject.toml                  # Project dependencies
├── co2_emissions_data.csv          # Historical emissions dataset
├── sector_emissions_data.csv       # Sector-wise emissions dataset
├── models/                         # Trained ML models directory
│   ├── lstm_*.keras               # Country-specific LSTM models
│   ├── scaler_*.pkl               # Data scalers for each country
│   └── predictions.pkl            # Pre-computed predictions
├── .streamlit/
│   └── config.toml                # Streamlit configuration
└── README.md                       # This file
```

## 🎯 Usage Guide

### 1. Home Page
- Select a country from the dropdown menu
- View global overview statistics
- Navigate to detailed analysis

### 2. Emission Trends
- Visualize historical data (2000-2023)
- View AI predictions (2024-2026)
- Analyze key statistics and metrics

### 3. Insights & Recommendations
- Get AI-generated insights specific to the selected country
- Review actionable recommendations for emission reduction
- Download comprehensive PDF reports

### 4. Sector-Wise Analysis
- Explore emissions by Transportation, Industry, and Energy sectors
- View historical trends and distribution charts
- Get sector-specific reduction strategies

### 5. Policy Simulator
- Adjust policy intervention sliders
- Model impacts of various strategies:
  - Electric vehicle adoption
  - Renewable energy transition
  - Carbon capture technology
  - Reforestation programs
  - And more...
- Visualize projected emission reductions

## 🧠 Machine Learning Architecture

### LSTM Model Structure
```
Input Layer (5 timesteps)
    ↓
LSTM Layer (64 units) + Dropout (0.2)
    ↓
LSTM Layer (32 units) + Dropout (0.2)
    ↓
Dense Layer (16 units, ReLU)
    ↓
Output Layer (1 unit)
```

### Training Details
- **Lookback Window**: 5 years
- **Train/Test Split**: 80/20
- **Optimizer**: Adam
- **Loss Function**: Mean Squared Error (MSE)
- **Early Stopping**: Patience of 10 epochs
- **Validation**: Time-series cross-validation

## 📊 Supported Countries

The application currently supports emission analysis for:

1. 🇺🇸 United States
2. 🇨🇳 China
3. 🇮🇳 India
4. 🇷🇺 Russia
5. 🇯🇵 Japan
6. 🇩🇪 Germany
7. 🇧🇷 Brazil
8. 🇨🇦 Canada
9. 🇬🇧 United Kingdom
10. 🇦🇺 Australia

## 🛠️ Technologies Used

### Core Framework
- **Streamlit**: Interactive web application framework
- **Python**: Primary programming language

### Machine Learning
- **TensorFlow/Keras**: Deep learning framework for LSTM models
- **scikit-learn**: Data preprocessing and scaling

### Data Processing
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations

### Visualization
- **Plotly**: Interactive charts and graphs
- **ReportLab**: PDF report generation

## 📈 Data Sources

The application uses synthetic data generated based on realistic emission patterns. For production use, integrate with real data sources such as:

- [Global Carbon Project](https://www.globalcarbonproject.org/)
- [World Bank Climate Data](https://data.worldbank.org/topic/climate-change)
- [IEA CO2 Emissions Statistics](https://www.iea.org/data-and-statistics)
- [EDGAR - Emissions Database](https://edgar.jrc.ec.europa.eu/)

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Development Guidelines
- Follow PEP 8 style guidelines
- Add docstrings to all functions
- Include unit tests for new features
- Update documentation as needed

## 🐛 Known Issues & Limitations

- Predictions are based on historical patterns and may not account for sudden policy changes
- Synthetic data is used for demonstration; real-world data integration recommended
- Model retraining required when adding new countries
- PDF generation may be slow for large datasets

## 🔮 Future Enhancements

- [ ] Real-time data integration from global databases
- [ ] Support for more countries and regions
- [ ] Advanced forecasting models (Transformer, Prophet)
- [ ] Multi-language support
- [ ] API endpoints for programmatic access
- [ ] Mobile application
- [ ] Comparison mode for multiple countries
- [ ] Historical policy impact analysis
- [ ] Carbon offset calculator

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- **Your Name** - *Initial work* - [YourGitHub](https://github.com/yourusername)

## 🙏 Acknowledgments

- Climate data patterns inspired by real-world emission trends
- UI design influenced by modern environmental applications
- Deep learning architecture based on time-series forecasting best practices

## 📧 Contact

For questions, suggestions, or collaboration opportunities:

- **Email**: your.email@example.com
- **GitHub Issues**: [Create an issue](https://github.com/yourusername/CarbonInsight/issues)
- **LinkedIn**: [Your Profile](https://linkedin.com/in/yourprofile)

## 🌟 Star History

If you find this project useful, please consider giving it a star ⭐

---

**Built with ❤️ for a sustainable future**
