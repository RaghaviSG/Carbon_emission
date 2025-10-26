import pandas as pd
import numpy as np

def generate_sector_data():
    """
    Generate sector-wise CO2 emission data (Transportation, Industry, Energy)
    for multiple countries from 2000-2023.
    """
    
    countries_sector_distribution = {
        'United States': {
            'total_base': 5000,
            'transportation': 0.35,
            'industry': 0.28,
            'energy': 0.37
        },
        'China': {
            'total_base': 10000,
            'transportation': 0.25,
            'industry': 0.45,
            'energy': 0.30
        },
        'India': {
            'total_base': 2500,
            'transportation': 0.22,
            'industry': 0.48,
            'energy': 0.30
        },
        'Russia': {
            'total_base': 1700,
            'transportation': 0.30,
            'industry': 0.35,
            'energy': 0.35
        },
        'Japan': {
            'total_base': 1200,
            'transportation': 0.28,
            'industry': 0.42,
            'energy': 0.30
        },
        'Germany': {
            'total_base': 750,
            'transportation': 0.33,
            'industry': 0.34,
            'energy': 0.33
        },
        'Brazil': {
            'total_base': 500,
            'transportation': 0.38,
            'industry': 0.32,
            'energy': 0.30
        },
        'Canada': {
            'total_base': 550,
            'transportation': 0.37,
            'industry': 0.28,
            'energy': 0.35
        },
        'United Kingdom': {
            'total_base': 400,
            'transportation': 0.36,
            'industry': 0.24,
            'energy': 0.40
        },
        'Australia': {
            'total_base': 400,
            'transportation': 0.34,
            'industry': 0.36,
            'energy': 0.30
        }
    }
    
    years = range(2000, 2024)
    all_data = []
    
    np.random.seed(42)
    
    co2_df = pd.read_csv('co2_emissions_data.csv')
    
    for country, params in countries_sector_distribution.items():
        country_co2 = co2_df[co2_df['Country'] == country]
        
        for year in years:
            total_emission = country_co2[country_co2['Year'] == year]['CO2_Emission'].values[0]
            
            transport_variation = np.random.normal(1.0, 0.05)
            industry_variation = np.random.normal(1.0, 0.05)
            energy_variation = np.random.normal(1.0, 0.05)
            
            transport_emission = total_emission * params['transportation'] * transport_variation
            industry_emission = total_emission * params['industry'] * industry_variation
            energy_emission = total_emission * params['energy'] * energy_variation
            
            total_sectors = transport_emission + industry_emission + energy_emission
            normalization_factor = total_emission / total_sectors
            
            transport_emission *= normalization_factor
            industry_emission *= normalization_factor
            energy_emission *= normalization_factor
            
            all_data.append({
                'Country': country,
                'Year': year,
                'Transportation': round(transport_emission, 2),
                'Industry': round(industry_emission, 2),
                'Energy': round(energy_emission, 2),
                'Total': round(total_emission, 2)
            })
    
    df = pd.DataFrame(all_data)
    df = df.sort_values(['Country', 'Year']).reset_index(drop=True)
    
    return df

if __name__ == '__main__':
    df = generate_sector_data()
    df.to_csv('sector_emissions_data.csv', index=False)
    print("Sector dataset created successfully!")
    print(f"Total records: {len(df)}")
    print(f"\nSample data:\n{df.head(10)}")
    print(f"\nSample totals check:")
    print(df.head(5)[['Country', 'Year', 'Transportation', 'Industry', 'Energy', 'Total']])
