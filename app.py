import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from tensorflow.keras.models import load_model
import pickle
import os
from pdf_generator import create_country_report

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
def load_sector_data():
    """Load sector-wise emissions data"""
    df = pd.read_csv('sector_emissions_data.csv')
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

def page_sectors():
    """Sector-wise breakdown page"""
    if 'selected_country' not in st.session_state:
        st.warning("⚠️ Please select a country from the home page first.")
        if st.button("← Go to Home"):
            st.session_state.page = 'home'
            st.rerun()
        return
    
    country = st.session_state.selected_country
    
    st.markdown(f"""
        <div class="main-header">
            <h1>🏭 Sector-wise Breakdown</h1>
            <p>{country}</p>
        </div>
    """, unsafe_allow_html=True)
    
    sector_df = load_sector_data()
    country_sector_data = sector_df[sector_df['Country'] == country].sort_values('Year')
    
    st.markdown("### 📊 Emission Distribution by Sector")
    
    latest_year = 2023
    latest_data = country_sector_data[country_sector_data['Year'] == latest_year].iloc[0]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <h3 style="color: {NATURE_COLORS['primary']};">🚗 Transportation</h3>
                <h2 style="color: {NATURE_COLORS['secondary']};">{latest_data['Transportation']:.2f}</h2>
                <p style="color: {NATURE_COLORS['earth']};">Million Mt CO2</p>
                <p style="color: {NATURE_COLORS['primary']}; font-weight: 600;">
                    {(latest_data['Transportation']/latest_data['Total']*100):.1f}% of total
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <h3 style="color: {NATURE_COLORS['primary']};">🏭 Industry</h3>
                <h2 style="color: {NATURE_COLORS['secondary']};">{latest_data['Industry']:.2f}</h2>
                <p style="color: {NATURE_COLORS['earth']};">Million Mt CO2</p>
                <p style="color: {NATURE_COLORS['primary']}; font-weight: 600;">
                    {(latest_data['Industry']/latest_data['Total']*100):.1f}% of total
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
            <div class="metric-card">
                <h3 style="color: {NATURE_COLORS['primary']};">⚡ Energy</h3>
                <h2 style="color: {NATURE_COLORS['secondary']};">{latest_data['Energy']:.2f}</h2>
                <p style="color: {NATURE_COLORS['earth']};">Million Mt CO2</p>
                <p style="color: {NATURE_COLORS['primary']}; font-weight: 600;">
                    {(latest_data['Energy']/latest_data['Total']*100):.1f}% of total
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 📈 Historical Trends by Sector")
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=country_sector_data['Year'],
        y=country_sector_data['Transportation'],
        mode='lines+markers',
        name='Transportation',
        line=dict(color='#FF6B35', width=3),
        marker=dict(size=6),
        fill='tonexty',
        hovertemplate='<b>Transportation</b><br>Year: %{x}<br>Emission: %{y:.2f} Mt<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=country_sector_data['Year'],
        y=country_sector_data['Industry'],
        mode='lines+markers',
        name='Industry',
        line=dict(color='#8B7355', width=3),
        marker=dict(size=6),
        fill='tonexty',
        hovertemplate='<b>Industry</b><br>Year: %{x}<br>Emission: %{y:.2f} Mt<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=country_sector_data['Year'],
        y=country_sector_data['Energy'],
        mode='lines+markers',
        name='Energy',
        line=dict(color='#87CEEB', width=3),
        marker=dict(size=6),
        fill='tozeroy',
        hovertemplate='<b>Energy</b><br>Year: %{x}<br>Emission: %{y:.2f} Mt<extra></extra>'
    ))
    
    fig.update_layout(
        title=f'{country} - Sector-wise CO2 Emissions (2000-2023)',
        xaxis_title='Year',
        yaxis_title='CO2 Emissions (Million Metric Tons)',
        hovermode='x unified',
        template='plotly_white',
        height=500,
        font=dict(size=14),
        plot_bgcolor='rgba(240,255,240,0.3)',
        paper_bgcolor='white'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### 🥧 Sector Distribution (2023)")
    
    pie_fig = go.Figure(data=[go.Pie(
        labels=['Transportation', 'Industry', 'Energy'],
        values=[latest_data['Transportation'], latest_data['Industry'], latest_data['Energy']],
        hole=0.4,
        marker=dict(colors=['#FF6B35', '#8B7355', '#87CEEB']),
        textinfo='label+percent',
        textfont=dict(size=16)
    )])
    
    pie_fig.update_layout(
        title=f'{country} - Emission Distribution by Sector',
        height=450,
        font=dict(size=14)
    )
    
    st.plotly_chart(pie_fig, use_container_width=True)
    
    st.markdown("### 💡 Sector-Specific Recommendations")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
            <div class="recommendation-box">
                <h3>🚗 Transportation</h3>
                <ul style="line-height: 1.8; color: {NATURE_COLORS['dark_green']};">
                    <li>Expand EV infrastructure</li>
                    <li>Promote public transit</li>
                    <li>Implement carbon taxes on fuel</li>
                    <li>Support remote work policies</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
            <div class="recommendation-box">
                <h3>🏭 Industry</h3>
                <ul style="line-height: 1.8; color: {NATURE_COLORS['dark_green']};">
                    <li>Carbon capture technology</li>
                    <li>Energy-efficient manufacturing</li>
                    <li>Green supply chains</li>
                    <li>Circular economy practices</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
            <div class="recommendation-box">
                <h3>⚡ Energy</h3>
                <ul style="line-height: 1.8; color: {NATURE_COLORS['dark_green']};">
                    <li>Transition to renewables</li>
                    <li>Smart grid systems</li>
                    <li>Energy storage solutions</li>
                    <li>Phase out coal power</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("← Back to Insights", use_container_width=True):
            st.session_state.page = 'insights'
            st.rerun()
    
    with col2:
        if st.button("🏠 Home", use_container_width=True):
            st.session_state.page = 'home'
            st.rerun()

def page_scenario():
    """Policy scenario simulator page"""
    if 'selected_country' not in st.session_state:
        st.warning("⚠️ Please select a country from the home page first.")
        if st.button("← Go to Home"):
            st.session_state.page = 'home'
            st.rerun()
        return
    
    country = st.session_state.selected_country
    
    st.markdown(f"""
        <div class="main-header">
            <h1>🎯 Policy Impact Simulator</h1>
            <p>{country}</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div class="country-card">
            <p style="font-size: 1.05rem; line-height: 1.8; color: #2D5016;">
                Model the impact of different policy interventions on future CO2 emissions. 
                Adjust the sliders to see how various strategies could affect emission levels by 2030.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    df = load_data()
    predictions = load_predictions()
    
    country_data = df[df['Country'] == country].sort_values('Year')
    baseline_2023 = country_data[country_data['Year'] == 2023]['CO2_Emission'].values[0]
    baseline_2026 = predictions[country][-1]
    
    st.markdown("### 🎛️ Policy Interventions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🚗 Transportation Policies")
        ev_adoption = st.slider(
            "Electric Vehicle Adoption Rate",
            0, 100, 30,
            help="Percentage of new vehicles that are electric by 2030"
        )
        
        public_transport = st.slider(
            "Public Transport Investment",
            0, 100, 40,
            help="Increase in public transportation usage (%)"
        )
        
        st.markdown("#### 🏭 Industrial Policies")
        carbon_capture = st.slider(
            "Carbon Capture Implementation",
            0, 100, 20,
            help="Percentage of industries with carbon capture technology"
        )
        
        energy_efficiency = st.slider(
            "Industrial Energy Efficiency",
            0, 100, 35,
            help="Improvement in industrial energy efficiency (%)"
        )
    
    with col2:
        st.markdown("#### ⚡ Energy Policies")
        renewable_energy = st.slider(
            "Renewable Energy Share",
            0, 100, 50,
            help="Percentage of energy from renewable sources by 2030"
        )
        
        coal_phaseout = st.slider(
            "Coal Phase-out Progress",
            0, 100, 45,
            help="Reduction in coal-based energy generation (%)"
        )
        
        st.markdown("#### 🌳 Environmental Policies")
        reforestation = st.slider(
            "Reforestation Programs",
            0, 100, 25,
            help="Scale of tree planting initiatives (%)"
        )
        
        carbon_tax = st.slider(
            "Carbon Tax Effectiveness",
            0, 100, 30,
            help="Economic incentive level for emission reduction (%)"
        )
    
    transport_impact = (ev_adoption * 0.004 + public_transport * 0.003) / 100
    industry_impact = (carbon_capture * 0.005 + energy_efficiency * 0.004) / 100
    energy_impact = (renewable_energy * 0.006 + coal_phaseout * 0.005) / 100
    environmental_impact = (reforestation * 0.002 + carbon_tax * 0.003) / 100
    
    total_reduction = transport_impact + industry_impact + energy_impact + environmental_impact
    
    projected_2030_baseline = baseline_2026 * 1.02
    
    projected_2030_with_policies = projected_2030_baseline * (1 - total_reduction)
    
    reduction_amount = projected_2030_baseline - projected_2030_with_policies
    reduction_percent = (reduction_amount / projected_2030_baseline) * 100
    
    st.markdown("---")
    st.markdown("### 📊 Projected Impact")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <h4 style="color: {NATURE_COLORS['primary']};">2030 Baseline</h4>
                <h2 style="color: {NATURE_COLORS['earth']};">{projected_2030_baseline:.2f}</h2>
                <p style="color: {NATURE_COLORS['earth']};">Million Mt (no intervention)</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <h4 style="color: {NATURE_COLORS['primary']};">2030 with Policies</h4>
                <h2 style="color: {NATURE_COLORS['dark_green']};">{projected_2030_with_policies:.2f}</h2>
                <p style="color: {NATURE_COLORS['dark_green']};">Million Mt</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
            <div class="metric-card">
                <h4 style="color: {NATURE_COLORS['primary']};">Reduction Achieved</h4>
                <h2 style="color: {NATURE_COLORS['secondary']};">{reduction_amount:.2f}</h2>
                <p style="color: {NATURE_COLORS['secondary']};">Million Mt ({reduction_percent:.1f}%)</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 📈 Scenario Visualization")
    
    scenario_years = [2023, 2026, 2030]
    baseline_scenario = [baseline_2023, baseline_2026, projected_2030_baseline]
    policy_scenario = [baseline_2023, baseline_2026, projected_2030_with_policies]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=scenario_years,
        y=baseline_scenario,
        mode='lines+markers',
        name='Business as Usual',
        line=dict(color=NATURE_COLORS['sunset'], width=3, dash='dash'),
        marker=dict(size=10),
        hovertemplate='<b>Business as Usual</b><br>Year: %{x}<br>Emission: %{y:.2f} Mt<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=scenario_years,
        y=policy_scenario,
        mode='lines+markers',
        name='With Policy Interventions',
        line=dict(color=NATURE_COLORS['dark_green'], width=3),
        marker=dict(size=10),
        hovertemplate='<b>With Policies</b><br>Year: %{x}<br>Emission: %{y:.2f} Mt<extra></extra>'
    ))
    
    fig.add_shape(
        type="rect",
        x0=2029.5, x1=2030.5,
        y0=min(policy_scenario), y1=max(baseline_scenario),
        fillcolor=NATURE_COLORS['light_green'],
        opacity=0.2,
        line_width=0,
    )
    
    fig.update_layout(
        title=f'{country} - Policy Impact Scenario (2023-2030)',
        xaxis_title='Year',
        yaxis_title='CO2 Emissions (Million Metric Tons)',
        hovermode='x unified',
        template='plotly_white',
        height=500,
        font=dict(size=14),
        plot_bgcolor='rgba(240,255,240,0.3)',
        paper_bgcolor='white'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### 💡 Impact Analysis")
    
    if reduction_percent > 20:
        impact_level = "Excellent"
        impact_color = NATURE_COLORS['dark_green']
        impact_emoji = "🌟"
    elif reduction_percent > 10:
        impact_level = "Good"
        impact_color = NATURE_COLORS['secondary']
        impact_emoji = "✅"
    elif reduction_percent > 5:
        impact_level = "Moderate"
        impact_color = NATURE_COLORS['earth']
        impact_emoji = "⚠️"
    else:
        impact_level = "Limited"
        impact_color = NATURE_COLORS['sunset']
        impact_emoji = "📊"
    
    st.markdown(f"""
        <div class="insight-box">
            <h3>{impact_emoji} Impact Assessment: {impact_level}</h3>
            <p style="font-size: 1.1rem; line-height: 1.6;">
                The selected policy interventions would reduce CO2 emissions by 
                <strong style="color: {impact_color};">{reduction_amount:.2f} million metric tons</strong> 
                ({reduction_percent:.1f}%) by 2030 compared to the business-as-usual scenario.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
            <div class="recommendation-box">
                <h3>🎯 Key Contributing Factors</h3>
                <ul style="line-height: 1.8; color: {NATURE_COLORS['dark_green']};">
                    <li>Energy sector policies: {(energy_impact * 100):.1f}% reduction</li>
                    <li>Industrial measures: {(industry_impact * 100):.1f}% reduction</li>
                    <li>Transportation changes: {(transport_impact * 100):.1f}% reduction</li>
                    <li>Environmental programs: {(environmental_impact * 100):.1f}% reduction</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
            <div class="recommendation-box">
                <h3>💪 Next Steps</h3>
                <ul style="line-height: 1.8; color: {NATURE_COLORS['dark_green']};">
                    <li>Set clear implementation timelines</li>
                    <li>Allocate budgets for priority areas</li>
                    <li>Establish monitoring frameworks</li>
                    <li>Engage stakeholders across sectors</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("← Back to Insights", use_container_width=True):
            st.session_state.page = 'insights'
            st.rerun()
    
    with col2:
        if st.button("🏠 Home", use_container_width=True):
            st.session_state.page = 'home'
            st.rerun()

def page_comparison():
    """Country comparison page"""
    st.markdown("""
        <div class="main-header">
            <h1>🔄 Country Comparison</h1>
            <p>Compare CO2 Emissions Across Multiple Countries</p>
        </div>
    """, unsafe_allow_html=True)
    
    df = load_data()
    predictions = load_predictions()
    countries = sorted(df['Country'].unique())
    
    st.markdown("### 🌍 Select Countries to Compare")
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_countries = st.multiselect(
            "Choose 2-5 countries:",
            countries,
            default=['United States', 'China'] if 'comparison_countries' not in st.session_state else st.session_state.get('comparison_countries', ['United States', 'China']),
            max_selections=5
        )
    
    if len(selected_countries) < 2:
        st.warning("⚠️ Please select at least 2 countries to compare.")
        return
    
    st.session_state.comparison_countries = selected_countries
    
    st.markdown("### 📊 Emission Trends Comparison")
    
    fig = go.Figure()
    
    colors = ['#2D5016', '#FF6B35', '#87CEEB', '#8B7355', '#90EE90']
    
    for idx, country in enumerate(selected_countries):
        country_data = df[df['Country'] == country].sort_values('Year')
        historical_years = country_data['Year'].values
        historical_emissions = country_data['CO2_Emission'].values
        
        future_years = [2024, 2025, 2026]
        future_emissions = predictions[country]
        
        color = colors[idx % len(colors)]
        
        fig.add_trace(go.Scatter(
            x=historical_years,
            y=historical_emissions,
            mode='lines+markers',
            name=f'{country} (Historical)',
            line=dict(color=color, width=2),
            marker=dict(size=6),
            hovertemplate=f'<b>{country}</b><br>Year: %{{x}}<br>Emission: %{{y:.2f}} Mt<extra></extra>'
        ))
        
        fig.add_trace(go.Scatter(
            x=future_years,
            y=future_emissions,
            mode='lines+markers',
            name=f'{country} (Predicted)',
            line=dict(color=color, width=2, dash='dash'),
            marker=dict(size=8, symbol='star'),
            hovertemplate=f'<b>{country}</b><br>Year: %{{x}}<br>Predicted: %{{y:.2f}} Mt<extra></extra>'
        ))
        
        fig.add_trace(go.Scatter(
            x=[historical_years[-1], future_years[0]],
            y=[historical_emissions[-1], future_emissions[0]],
            mode='lines',
            line=dict(color=color, width=1, dash='dot'),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    fig.update_layout(
        title='Multi-Country CO2 Emissions Comparison (2000-2026)',
        xaxis_title='Year',
        yaxis_title='CO2 Emissions (Million Metric Tons)',
        hovermode='x unified',
        template='plotly_white',
        height=600,
        font=dict(size=12),
        plot_bgcolor='rgba(240,255,240,0.3)',
        paper_bgcolor='white',
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### 📈 Comparative Statistics")
    
    comparison_data = []
    for country in selected_countries:
        country_data = df[df['Country'] == country].sort_values('Year')
        latest_emission = country_data[country_data['Year'] == 2023]['CO2_Emission'].values[0]
        earliest_emission = country_data[country_data['Year'] == 2000]['CO2_Emission'].values[0]
        predicted_2026 = predictions[country][-1]
        
        change_2000_2023 = latest_emission - earliest_emission
        percent_change = ((latest_emission - earliest_emission) / earliest_emission) * 100
        future_change = predicted_2026 - latest_emission
        
        comparison_data.append({
            'Country': country,
            '2000 Emissions': f"{earliest_emission:.2f}",
            '2023 Emissions': f"{latest_emission:.2f}",
            '2026 Prediction': f"{predicted_2026:.2f}",
            'Change (2000-2023)': f"{change_2000_2023:+.2f} ({percent_change:+.1f}%)",
            'Future Trend': f"{future_change:+.2f}"
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    
    st.markdown("### 🏆 Rankings")
    
    col1, col2, col3 = st.columns(3)
    
    latest_data = df[df['Year'] == 2023]
    country_emissions = latest_data[latest_data['Country'].isin(selected_countries)].sort_values('CO2_Emission', ascending=False)
    
    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <h4 style="color: {NATURE_COLORS['primary']};">🥇 Highest Emitter (2023)</h4>
                <h2 style="color: {NATURE_COLORS['sunset']}; font-size: 1.8rem;">{country_emissions.iloc[0]['Country']}</h2>
                <p style="color: {NATURE_COLORS['earth']};">{country_emissions.iloc[0]['CO2_Emission']:.2f} Mt</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <h4 style="color: {NATURE_COLORS['primary']};">🥉 Lowest Emitter (2023)</h4>
                <h2 style="color: {NATURE_COLORS['dark_green']}; font-size: 1.8rem;">{country_emissions.iloc[-1]['Country']}</h2>
                <p style="color: {NATURE_COLORS['earth']};">{country_emissions.iloc[-1]['CO2_Emission']:.2f} Mt</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        total_emissions = country_emissions['CO2_Emission'].sum()
        st.markdown(f"""
            <div class="metric-card">
                <h4 style="color: {NATURE_COLORS['primary']};">🌍 Combined Total</h4>
                <h2 style="color: {NATURE_COLORS['secondary']}; font-size: 1.8rem;">{total_emissions:.0f}</h2>
                <p style="color: {NATURE_COLORS['earth']};">Million Mt</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    if st.button("🏠 Back to Home", use_container_width=False):
        st.session_state.page = 'home'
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
    
    st.markdown("### 📄 Export Report")
    
    if st.button("📥 Download PDF Report", use_container_width=False, type="primary"):
        with st.spinner('Generating PDF report...'):
            try:
                pdf_filename = create_country_report(country, insights, recommendations, df, predictions)
                
                with open(pdf_filename, 'rb') as f:
                    pdf_data = f.read()
                
                st.download_button(
                    label="⬇️ Click to Download Report",
                    data=pdf_data,
                    file_name=pdf_filename,
                    mime="application/pdf",
                    use_container_width=False
                )
                
                os.remove(pdf_filename)
                
                st.success(f"✅ PDF report for {country} is ready to download!")
            except Exception as e:
                st.error(f"Error generating PDF: {str(e)}")
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("← Back to Trends", use_container_width=True):
            st.session_state.page = 'trends'
            st.rerun()
    
    with col2:
        if st.button("🏭 Sector Breakdown", use_container_width=True):
            st.session_state.page = 'sectors'
            st.rerun()
    
    with col3:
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
        
        if st.button("🏭 Sector Breakdown", use_container_width=True, key='nav_sectors'):
            if 'selected_country' in st.session_state:
                st.session_state.page = 'sectors'
                st.rerun()
            else:
                st.warning("Select a country first!")
        
        if st.button("🎯 Policy Simulator", use_container_width=True, key='nav_scenario'):
            if 'selected_country' in st.session_state:
                st.session_state.page = 'scenario'
                st.rerun()
            else:
                st.warning("Select a country first!")
        
        if st.button("🔄 Compare Countries", use_container_width=True, key='nav_comparison'):
            st.session_state.page = 'comparison'
            st.rerun()
        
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
    elif st.session_state.page == 'sectors':
        page_sectors()
    elif st.session_state.page == 'scenario':
        page_scenario()
    elif st.session_state.page == 'comparison':
        page_comparison()

if __name__ == '__main__':
    main()
