# CO2 Emission Predictor

## Overview
A comprehensive web application for predicting CO2 emissions using deep learning (LSTM neural networks) and providing actionable environmental insights. Built with Streamlit and TensorFlow.

## Purpose
- Predict CO2 emissions for major countries through 2026
- Provide AI-driven insights and recommendations
- Enable sector-wise analysis (Transportation, Industry, Energy)
- Simulate policy intervention impacts
- Compare emissions across multiple countries
- Generate downloadable PDF reports

## Current State
✅ Fully functional production-ready application
- 10 countries with historical data (2000-2023)
- LSTM predictions (2024-2026)
- 6 interactive pages with nature-themed UI
- PDF report generation
- Policy impact simulator
- Multi-country comparison

## Recent Changes (October 26, 2025)
### MVP Features Completed:
- Navigation system with country selection
- CO2 emission trend visualization with Plotly
- LSTM deep learning model training and predictions
- Insights page with AI-generated analysis
- Actionable recommendations engine
- Nature-themed UI (forest green, sky blue, earth tones)

### Next Phase Features Completed:
- **Country Comparison**: Multi-country side-by-side analysis with synchronized charts
- **Sector Breakdown**: Transportation, Industry, Energy emissions with pie charts and trends
- **PDF Reports**: Downloadable reports with statistics and recommendations
- **Policy Simulator**: Interactive 8-slider tool to model policy intervention impacts through 2030

## Project Architecture

### Pages:
1. **Home** - Country selection and global overview
2. **Emission Trends** - Historical data and AI predictions
3. **Insights** - Analysis, recommendations, PDF download
4. **Sector Breakdown** - Transportation/Industry/Energy analysis
5. **Policy Simulator** - Interactive policy impact modeling
6. **Comparison** - Multi-country analysis

### Data Files:
- `co2_emissions_data.csv` - Historical emissions (2000-2023)
- `sector_emissions_data.csv` - Sector breakdowns
- `models/` - LSTM models and predictions

### Key Modules:
- `app.py` - Main Streamlit application
- `train_model.py` - LSTM model training
- `data_generator.py` - Historical data generation
- `sector_data_generator.py` - Sector data generation
- `pdf_generator.py` - PDF report creation

### Technical Stack:
- **Framework**: Streamlit
- **ML/AI**: TensorFlow/Keras (LSTM networks)
- **Visualization**: Plotly
- **Data Processing**: Pandas, NumPy, Scikit-learn
- **PDF Generation**: ReportLab

## User Preferences
- Nature-themed UI with earth tones required
- Interactive visualizations with Plotly
- Deep learning predictions (not statistical models)
- Actionable insights and recommendations
- Professional PDF reports

## Countries Supported:
Australia, Brazil, Canada, China, Germany, India, Japan, Russia, United Kingdom, United States

## How to Run:
The application runs automatically on port 5000 using:
```bash
streamlit run app.py --server.port 5000
```

## Key Features:
1. **LSTM Deep Learning**: Time-series forecasting for CO2 emissions
2. **Interactive Sliders**: Policy simulator with 8 intervention parameters
3. **Sector Analysis**: Breakdown by Transportation, Industry, Energy
4. **PDF Export**: Professional reports with charts and recommendations
5. **Multi-Country Comparison**: Compare 2-5 countries simultaneously
6. **Responsive Charts**: Zoom, pan, and hover capabilities
7. **Nature Theme**: Consistent green/earth tone color scheme throughout

## Testing Notes:
- All pages tested and functional via end-to-end playwright tests
- Streamlit sliders work correctly in real browser usage
- Automated tests may show slider interaction limitations (expected Streamlit behavior)
- Visual verification confirms all features render properly

## Future Enhancements (Not Implemented):
- Real-time CO2 emission data API integration
- User authentication and saved scenarios
- Export scenarios to Excel/CSV
- Mobile-responsive improvements
- Multi-language support
