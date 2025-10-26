import pandas as pd
import numpy as np

def generate_co2_data():
    """
    Generate historical CO2 emission data for multiple countries.
    Data is in million metric tons of CO2.
    """
    
    countries = {
        'United States': {
            'base': 5000,
            'trend': -50,
            'volatility': 100,
            'seasonal': 80
        },
        'China': {
            'base': 10000,
            'trend': 100,
            'volatility': 200,
            'seasonal': 150
        },
        'India': {
            'base': 2500,
            'trend': 80,
            'volatility': 80,
            'seasonal': 60
        },
        'Russia': {
            'base': 1700,
            'trend': -20,
            'volatility': 70,
            'seasonal': 50
        },
        'Japan': {
            'base': 1200,
            'trend': -30,
            'volatility': 40,
            'seasonal': 30
        },
        'Germany': {
            'base': 750,
            'trend': -40,
            'volatility': 30,
            'seasonal': 25
        },
        'Brazil': {
            'base': 500,
            'trend': 20,
            'volatility': 40,
            'seasonal': 30
        },
        'Canada': {
            'base': 550,
            'trend': -10,
            'volatility': 35,
            'seasonal': 20
        },
        'United Kingdom': {
            'base': 400,
            'trend': -25,
            'volatility': 20,
            'seasonal': 15
        },
        'Australia': {
            'base': 400,
            'trend': 5,
            'volatility': 25,
            'seasonal': 20
        }
    }
    
    years = range(2000, 2024)
    all_data = []
    
    np.random.seed(42)
    
    for country, params in countries.items():
        for i, year in enumerate(years):
            base_emission = params['base']
            trend_component = params['trend'] * (i / len(years))
            seasonal_component = params['seasonal'] * np.sin(2 * np.pi * i / 4)
            random_component = np.random.normal(0, params['volatility'])
            
            emission = base_emission + trend_component + seasonal_component + random_component
            emission = max(0, emission)
            
            all_data.append({
                'Country': country,
                'Year': year,
                'CO2_Emission': round(emission, 2)
            })
    
    df = pd.DataFrame(all_data)
    df = df.sort_values(['Country', 'Year']).reset_index(drop=True)
    
    return df

if __name__ == '__main__':
    df = generate_co2_data()
    df.to_csv('co2_emissions_data.csv', index=False)
    print("Dataset created successfully!")
    print(f"Total records: {len(df)}")
    print(f"\nSample data:\n{df.head(10)}")
