import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from tensorflow.keras.models import load_model
import pickle
import os

st.set_page_config(
    page_title="CO2 Emission Predictor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

NATURE_COLORS = {
    'primary': '#2D5016',
    'secondary': '#4A7C59',
    'accent': '#87CEEB',
    'earth': '#8B7355',
    'light_green': '#90EE90',
    'dark_green': '#1B4D3E',
    'sky': '#87CEEB',
    'sunset': '#FF6B35',
    'background': '#F5F5DC'
}

st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    * {{
        font-family: 'Poppins', sans-serif;
    }}
    
    .stApp {{
        background: linear-gradient(135deg, {NATURE_COLORS['background']} 0%, #E8F5E9 100%);
    }}
    
    .main-header {{
        background: linear-gradient(135deg, {NATURE_COLORS['primary']} 0%, {NATURE_COLORS['secondary']} 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }}
    
    .main-header h1 {{
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }}
    
    .main-header p {{
        font-size: 1.2rem;
        opacity: 0.9;
    }}
    
    .nav-button {{
        background: linear-gradient(135deg, {NATURE_COLORS['secondary']} 0%, {NATURE_COLORS['primary']} 100%);
        color: white;
        padding: 1rem 2rem;
        border-radius: 10px;
        border: none;
        font-size: 1.1rem;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        width: 100%;
        margin: 0.5rem 0;
    }}
    
    .nav-button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.2);
    }}
    
    .country-card {{
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin: 1rem 0;
        border-left: 5px solid {NATURE_COLORS['secondary']};
        transition: all 0.3s ease;
    }}
    
    .country-card:hover {{
        transform: translateX(5px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }}
    
    .metric-card {{
        background: linear-gradient(135deg, white 0%, {NATURE_COLORS['light_green']} 100%);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 3px 5px rgba(0,0,0,0.1);
        text-align: center;
        border: 2px solid {NATURE_COLORS['secondary']};
    }}
    
    .insight-box {{
        background: linear-gradient(135deg, #FFF8DC 0%, #F0E68C 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid {NATURE_COLORS['sunset']};
        margin: 1rem 0;
        box-shadow: 0 3px 5px rgba(0,0,0,0.1);
    }}
    
    .recommendation-box {{
        background: linear-gradient(135deg, #E8F5E9 0%, #C8E6C9 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid {NATURE_COLORS['dark_green']};
        margin: 1rem 0;
        box-shadow: 0 3px 5px rgba(0,0,0,0.1);
    }}
    
    .stSelectbox {{
        background-color: white;
        border-radius: 10px;
    }}
    
    div[data-baseweb="select"] > div {{
        background-color: white;
        border: 2px solid {NATURE_COLORS['secondary']};
        border-radius: 10px;
    }}
    
    .stButton > button {{
        background: linear-gradient(135deg, {NATURE_COLORS['secondary']} 0%, {NATURE_COLORS['primary']} 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }}
    
    .stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.2);
    }}
    
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {NATURE_COLORS['dark_green']} 0%, {NATURE_COLORS['secondary']} 100%);
    }}
    
    [data-testid="stSidebar"] * {{
        color: white !important;
    }}
    
    .sidebar-title {{
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 1rem;
        text-align: center;
        padding: 1rem;
        background: rgba(255,255,255,0.1);
        border-radius: 10px;
    }}
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load CO2 emissions data"""
    df = pd.read_csv('co2_emissions_data.csv')
    return df

@st.cache_data
def load_predictions():
    """Load pre-computed predictions"""
    with open('models/predictions.pkl', 'rb') as f:
        predictions = pickle.load(f)
    return predictions

def get_country_insights(country, df, predictions):
    """Generate insights for a specific country"""
    country_data = df[df['Country'] == country].sort_values('Year')
    
    latest_year = country_data['Year'].max()
    latest_emission = country_data[country_data['Year'] == latest_year]['CO2_Emission'].values[0]
    earliest_emission = country_data[country_data['Year'] == country_data['Year'].min()]['CO2_Emission'].values[0]
    
    total_change = latest_emission - earliest_emission
    percent_change = ((latest_emission - earliest_emission) / earliest_emission) * 100
    
    avg_emission = country_data['CO2_Emission'].mean()
    max_emission = country_data['CO2_Emission'].max()
    min_emission = country_data['CO2_Emission'].min()
    max_year = country_data[country_data['CO2_Emission'] == max_emission]['Year'].values[0]
    
    future_preds = predictions[country]
    predicted_2026 = future_preds[-1]
    future_trend = "increasing" if predicted_2026 > latest_emission else "decreasing"
    
    return {
        'latest_emission': latest_emission,
        'total_change': total_change,
        'percent_change': percent_change,
        'avg_emission': avg_emission,
        'max_emission': max_emission,
        'min_emission': min_emission,
        'max_year': max_year,
        'predicted_2026': predicted_2026,
        'future_trend': future_trend
    }

def get_recommendations(insights, country):
    """Generate country-specific recommendations"""
    recommendations = []
    
    if insights['future_trend'] == 'increasing':
        recommendations.append({
            'title': '🚨 Urgent Action Required',
            'description': f"Emissions are projected to increase by {abs(insights['predicted_2026'] - insights['latest_emission']):.2f} million metric tons by 2026. Immediate intervention is critical."
        })
    
    if insights['percent_change'] > 0:
        recommendations.append({
            'title': '🌱 Transition to Renewable Energy',
            'description': 'Accelerate the shift from fossil fuels to solar, wind, and hydroelectric power. Target 50% renewable energy by 2030.'
        })
    else:
        recommendations.append({
            'title': '✅ Maintain Current Progress',
            'description': f'{country} has reduced emissions by {abs(insights["percent_change"]):.1f}%. Continue implementing successful policies and share best practices globally.'
        })
    
    if insights['latest_emission'] > insights['avg_emission']:
        recommendations.append({
            'title': '🏭 Industrial Efficiency Programs',
            'description': 'Implement carbon capture technologies and energy efficiency standards for heavy industries.'
        })
    
    recommendations.append({
        'title': '🚗 Sustainable Transportation',
        'description': 'Promote electric vehicles, expand public transit, and develop cycling infrastructure to reduce transport emissions.'
    })
    
    recommendations.append({
        'title': '🌳 Reforestation Initiatives',
        'description': 'Launch large-scale tree planting programs. Every million trees can absorb approximately 20,000 tons of CO2 annually.'
    })
    
    recommendations.append({
        'title': '💡 Energy Efficiency Standards',
        'description': 'Mandate energy-efficient appliances, LED lighting, and smart grid technology for homes and businesses.'
    })
    
    if insights['max_emission'] - insights['latest_emission'] > 100:
        recommendations.append({
            'title': '📊 Policy Success Analysis',
            'description': f'Emissions peaked in {insights["max_year"]} and have since decreased. Analyze successful policies and expand their implementation.'
        })
    
    return recommendations

def page_home():
    """Home page with country selection"""
    st.markdown("""
        <div class="main-header">
            <h1>🌍 CO2 Emission Predictor</h1>
            <p>Deep Learning-Powered Environmental Insights</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🌿 Welcome to the CO2 Emission Analysis Platform")
    
    st.markdown("""
        <div class="country-card">
            <p style="font-size: 1.1rem; color: #2D5016; line-height: 1.8;">
                This platform uses advanced <strong>LSTM neural networks</strong> to predict CO2 emissions 
                and provide actionable insights for environmental sustainability. Our deep learning model 
                analyzes historical emission patterns to forecast future trends and recommend evidence-based 
                mitigation strategies.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🗺️ Select a Country")
    
    df = load_data()
    countries = sorted(df['Country'].unique())
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        selected_country = st.selectbox(
            "Choose a country to analyze:",
            countries,
            key='country_selector',
            label_visibility='collapsed'
        )
        
        if st.button("🔍 Analyze Emissions", use_container_width=True):
            st.session_state.selected_country = selected_country
            st.session_state.page = 'trends'
            st.rerun()
    
    st.markdown("---")
    
    st.markdown("### 📊 Global Overview")
    
    latest_year = df['Year'].max()
    latest_data = df[df['Year'] == latest_year].sort_values('CO2_Emission', ascending=False)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <h3 style="color: {NATURE_COLORS['primary']};">🏭 Total Countries</h3>
                <h2 style="color: {NATURE_COLORS['secondary']}; font-size: 2.5rem;">{len(countries)}</h2>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        top_emitter = latest_data.iloc[0]
        st.markdown(f"""
            <div class="metric-card">
                <h3 style="color: {NATURE_COLORS['primary']};">🔝 Top Emitter</h3>
                <h2 style="color: {NATURE_COLORS['secondary']}; font-size: 2rem;">{top_emitter['Country']}</h2>
                <p style="color: {NATURE_COLORS['earth']};">{top_emitter['CO2_Emission']:.2f} Mt</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        global_total = latest_data['CO2_Emission'].sum()
        st.markdown(f"""
            <div class="metric-card">
                <h3 style="color: {NATURE_COLORS['primary']};">🌍 Global Total</h3>
                <h2 style="color: {NATURE_COLORS['secondary']}; font-size: 2rem;">{global_total:.0f}</h2>
                <p style="color: {NATURE_COLORS['earth']};">Million Metric Tons</p>
            </div>
        """, unsafe_allow_html=True)

def page_trends():
    """CO2 emission trends page"""
    if 'selected_country' not in st.session_state:
        st.warning("⚠️ Please select a country from the home page first.")
        if st.button("← Go to Home"):
            st.session_state.page = 'home'
            st.rerun()
        return
    
    country = st.session_state.selected_country
    
    st.markdown(f"""
        <div class="main-header">
            <h1>📈 CO2 Emission Trends</h1>
            <p>{country}</p>
        </div>
    """, unsafe_allow_html=True)
    
    df = load_data()
    predictions = load_predictions()
    
    country_data = df[df['Country'] == country].sort_values('Year')
    
    historical_years = country_data['Year'].values
    historical_emissions = country_data['CO2_Emission'].values
    
    future_years = [2024, 2025, 2026]
    future_emissions = predictions[country]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=historical_years,
        y=historical_emissions,
        mode='lines+markers',
        name='Historical Data',
        line=dict(color=NATURE_COLORS['secondary'], width=3),
        marker=dict(size=8, color=NATURE_COLORS['primary']),
        hovertemplate='<b>Year:</b> %{x}<br><b>Emission:</b> %{y:.2f} Mt<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=future_years,
        y=future_emissions,
        mode='lines+markers',
        name='AI Predictions',
        line=dict(color=NATURE_COLORS['sunset'], width=3, dash='dash'),
        marker=dict(size=10, color=NATURE_COLORS['sunset'], symbol='star'),
        hovertemplate='<b>Year:</b> %{x}<br><b>Predicted:</b> %{y:.2f} Mt<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=[historical_years[-1], future_years[0]],
        y=[historical_emissions[-1], future_emissions[0]],
        mode='lines',
        name='Connection',
        line=dict(color='gray', width=2, dash='dot'),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig.update_layout(
        title=f'{country} - CO2 Emissions Timeline (2000-2026)',
        xaxis_title='Year',
        yaxis_title='CO2 Emissions (Million Metric Tons)',
        hovermode='x unified',
        template='plotly_white',
        height=500,
        font=dict(size=14),
        plot_bgcolor='rgba(240,255,240,0.3)',
        paper_bgcolor='white',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### 📊 Key Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    latest_emission = historical_emissions[-1]
    predicted_2026 = future_emissions[-1]
    change = predicted_2026 - latest_emission
    
    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <h4 style="color: {NATURE_COLORS['primary']};">2023 Emissions</h4>
                <h2 style="color: {NATURE_COLORS['secondary']};">{latest_emission:.2f}</h2>
                <p style="color: {NATURE_COLORS['earth']};">Million Mt</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <h4 style="color: {NATURE_COLORS['primary']};">2026 Prediction</h4>
                <h2 style="color: {NATURE_COLORS['secondary']};">{predicted_2026:.2f}</h2>
                <p style="color: {NATURE_COLORS['earth']};">Million Mt</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        arrow = "↑" if change > 0 else "↓"
        color = NATURE_COLORS['sunset'] if change > 0 else NATURE_COLORS['dark_green']
        st.markdown(f"""
            <div class="metric-card">
                <h4 style="color: {NATURE_COLORS['primary']};">Projected Change</h4>
                <h2 style="color: {color};">{arrow} {abs(change):.2f}</h2>
                <p style="color: {NATURE_COLORS['earth']};">Million Mt</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col4:
        avg = historical_emissions.mean()
        st.markdown(f"""
            <div class="metric-card">
                <h4 style="color: {NATURE_COLORS['primary']};">Avg (2000-2023)</h4>
                <h2 style="color: {NATURE_COLORS['secondary']};">{avg:.2f}</h2>
                <p style="color: {NATURE_COLORS['earth']};">Million Mt</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("← Back to Home", use_container_width=True):
            st.session_state.page = 'home'
            st.rerun()
    
    with col2:
        if st.button("View Insights →", use_container_width=True):
            st.session_state.page = 'insights'
            st.rerun()

def page_insights():
    """Insights and recommendations page"""
    if 'selected_country' not in st.session_state:
        st.warning("⚠️ Please select a country from the home page first.")
        if st.button("← Go to Home"):
            st.session_state.page = 'home'
            st.rerun()
        return
    
    country = st.session_state.selected_country
    
    st.markdown(f"""
        <div class="main-header">
            <h1>💡 Insights & Recommendations</h1>
            <p>{country}</p>
        </div>
    """, unsafe_allow_html=True)
    
    df = load_data()
    predictions = load_predictions()
    
    insights = get_country_insights(country, df, predictions)
    
    st.markdown("### 🔍 AI-Generated Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        trend_emoji = "📈" if insights['total_change'] > 0 else "📉"
        trend_word = "increased" if insights['total_change'] > 0 else "decreased"
        st.markdown(f"""
            <div class="insight-box">
                <h3>{trend_emoji} Historical Trend Analysis</h3>
                <p style="font-size: 1.1rem; line-height: 1.6;">
                    From 2000 to 2023, <strong>{country}</strong> has {trend_word} its CO2 emissions 
                    by <strong>{abs(insights['total_change']):.2f} million metric tons</strong> 
                    ({abs(insights['percent_change']):.1f}%).
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        future_emoji = "⚠️" if insights['future_trend'] == 'increasing' else "✅"
        st.markdown(f"""
            <div class="insight-box">
                <h3>{future_emoji} Future Projection</h3>
                <p style="font-size: 1.1rem; line-height: 1.6;">
                    Our LSTM model predicts emissions will be <strong>{future_emoji} {insights['future_trend']}</strong> 
                    by 2026, reaching <strong>{insights['predicted_2026']:.2f} million metric tons</strong>.
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown(f"""
        <div class="insight-box">
            <h3>📊 Peak Emissions Period</h3>
            <p style="font-size: 1.1rem; line-height: 1.6;">
                The highest recorded emissions were <strong>{insights['max_emission']:.2f} million metric tons</strong> 
                in <strong>{insights['max_year']}</strong>. Current levels are 
                {abs(insights['max_emission'] - insights['latest_emission']):.2f} million metric tons 
                {'lower' if insights['latest_emission'] < insights['max_emission'] else 'higher'} than the peak.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🌱 Actionable Recommendations")
    
    recommendations = get_recommendations(insights, country)
    
    for i, rec in enumerate(recommendations):
        st.markdown(f"""
            <div class="recommendation-box">
                <h3>{rec['title']}</h3>
                <p style="font-size: 1.05rem; line-height: 1.6; color: #1B4D3E;">
                    {rec['description']}
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 🎯 Additional Strategies")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="country-card">
                <h4 style="color: #2D5016;">🏢 Corporate Action</h4>
                <ul style="color: #4A7C59;">
                    <li>Carbon pricing mechanisms</li>
                    <li>Green certifications</li>
                    <li>Supply chain optimization</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="country-card">
                <h4 style="color: #2D5016;">👥 Individual Action</h4>
                <ul style="color: #4A7C59;">
                    <li>Reduce meat consumption</li>
                    <li>Use public transportation</li>
                    <li>Energy-efficient homes</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="country-card">
                <h4 style="color: #2D5016;">🏛️ Policy Measures</h4>
                <ul style="color: #4A7C59;">
                    <li>Carbon tax implementation</li>
                    <li>Renewable subsidies</li>
                    <li>International agreements</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("← Back to Trends", use_container_width=True):
            st.session_state.page = 'trends'
            st.rerun()
    
    with col2:
        if st.button("🏠 Home", use_container_width=True):
            st.session_state.page = 'home'
            st.rerun()

def main():
    """Main application"""
    if 'page' not in st.session_state:
        st.session_state.page = 'home'
    
    with st.sidebar:
        st.markdown('<div class="sidebar-title">🌍 Navigation</div>', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        if st.button("🏠 Home", use_container_width=True, key='nav_home'):
            st.session_state.page = 'home'
            st.rerun()
        
        if st.button("📈 Emission Trends", use_container_width=True, key='nav_trends'):
            if 'selected_country' in st.session_state:
                st.session_state.page = 'trends'
                st.rerun()
            else:
                st.warning("Select a country first!")
        
        if st.button("💡 Insights", use_container_width=True, key='nav_insights'):
            if 'selected_country' in st.session_state:
                st.session_state.page = 'insights'
                st.rerun()
            else:
                st.warning("Select a country first!")
        
        st.markdown("---")
        
        if 'selected_country' in st.session_state:
            st.markdown(f"""
                <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin-top: 1rem;">
                    <p style="margin: 0;"><strong>Selected Country:</strong></p>
                    <p style="margin: 0.5rem 0 0 0; font-size: 1.2rem;">{st.session_state.selected_country}</p>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br><br>", unsafe_allow_html=True)
        
        st.markdown("""
            <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin-top: 1rem;">
                <h4 style="margin-top: 0;">ℹ️ About</h4>
                <p style="font-size: 0.9rem; line-height: 1.5;">
                    This platform uses LSTM deep learning to predict CO2 emissions and provide 
                    environmental insights based on historical data.
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    if st.session_state.page == 'home':
        page_home()
    elif st.session_state.page == 'trends':
        page_trends()
    elif st.session_state.page == 'insights':
        page_insights()

if __name__ == '__main__':
    main()
