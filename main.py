import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import streamlit as st

df = pd.read_csv('comedy_show_tour_data.csv')

category_columns = ['day_type']
numerical_columns = ['venue_capacity', 'ticket_price', 'venue_rent', 'marketing_spend', 'platform_fee']
columns = ['day_type', 'venue_capacity', 'ticket_price', 'venue_rent', 'marketing_spend', 'platform_fee']

y = df[['tickets_sold', 'gross_revenue', 'net_profit', 'occupancy_rate', 'is_profitable', 'total_expenses']]
x = df.drop(columns=['city', 'venue_name', 'show_id', 'net_profit', 'is_profitable', 'tickets_sold', 'gross_revenue', 'total_expenses', 'occupancy_rate'])



processed_columns = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), category_columns),
                  ('num', StandardScaler(), numerical_columns)],
                  remainder='passthrough'
)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=1)

model_pipeline = Pipeline([
    ('preprocessor', processed_columns),
    ('model', RandomForestRegressor())
])

model_pipeline.fit(x_train, y_train)

#print(prediction)



st.title('Project Chanakya')

day_type = st.selectbox(
    'Select daytype',
    ['Weekend', 'Weekday']
)
venue_capacity = st.slider('Venue Capacity', min_value=50, max_value=1000, step=10)
ticket_price = st.slider('Ticket Price', min_value=200, max_value=1000, step=10)
#occupancy_rate = st.slider('Occupancy Rate', min_value=0, max_value=100, step=1)
#tickets_sold = st.slider('Tickets Sold', min_value=0, max_value=1000, step=10)
#gross_revenue = st.slider('Gross Revenue', min_value=0, max_value=1000000, step=1000)
venue_rent = st.slider('Venue Rent', min_value=10000, max_value=200000, step=1000)
marketing_spend = st.slider('Marketing Spend', min_value=5000, max_value=100000, step=1000)
platform_fee = st.slider('Platform Fee', min_value=1000, max_value=20000, step=100)
#total_expenses = st.slider('Total Expenses', min_value=100000, max_value=1000000, step=10000)


sample = [day_type, venue_capacity, ticket_price, venue_rent, marketing_spend, platform_fee]
input_data = pd.DataFrame([sample], columns=columns)

prediction = model_pipeline.predict(input_data)
np.set_printoptions(suppress=True, precision=2)

tickets_sold = prediction[0][3] * venue_capacity
total_expenses = (tickets_sold*ticket_price) + venue_rent + marketing_spend + platform_fee

st.write(f'The profit generated is ₹{prediction[0][2]}')
st.write(f'This show has a {prediction[0][4]*100}% chance of being profitable')


