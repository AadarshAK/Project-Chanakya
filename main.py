import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import torch
from torch import nn
import streamlit as st

st.title('Project Chanakya')

day_type = st.selectbox(
    'Select daytype',
    ['Weekend', 'Weekday']
)

venue_capacity = st.slider('Venue Capacity', min_value=50, max_value=1000, step=10)
ticket_price = st.slider('Ticket Price', min_value=200, max_value=1000, step=10)
venue_rent = st.slider('Venue Rent', min_value=10000, max_value=200000, step=1000)
marketing_spend = st.slider('Marketing Spend', min_value=5000, max_value=100000, step=1000)
platform_fee = st.slider('Platform Fee', min_value=1000, max_value=20000, step=100)

user_df = pd.DataFrame([{
    "day_type": day_type,
    "venue_capacity": venue_capacity,
    "ticket_price": ticket_price,
    "venue_rent": venue_rent,
    "marketing_spend": marketing_spend,
    "platform_fee": platform_fee
}])

#Loading the dataset
df = pd.read_csv('comedy_show_tour_data.csv')
y = df[['occupancy_rate']]
x = df.drop(columns=['city', 'venue_name', 'show_id', 'net_profit', 'is_profitable', 'tickets_sold', 'gross_revenue', 'total_expenses', 'occupancy_rate'])

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


category_columns = ['day_type']
numerical_columns = ['venue_capacity', 'ticket_price', 'venue_rent', 'marketing_spend', 'platform_fee']



numerical_pipeline = Pipeline([
    ('scaler', StandardScaler())
])

category_pipeline = Pipeline([
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('cat', category_pipeline, category_columns),
    ('num', numerical_pipeline, numerical_columns)
])


x_train_processed = preprocessor.fit_transform(x_train)
x_test_processed = preprocessor.transform(x_test)

feature_names = preprocessor.get_feature_names_out()
price_idx = list(feature_names).index("num__ticket_price")
ticket_price_processed = x_train_processed[:, price_idx:price_idx+1]

user_input_processed = preprocessor.transform(user_df)

x_train_t = torch.tensor(x_train_processed, dtype=torch.float32)
x_test_t = torch.tensor(x_test_processed, dtype=torch.float32)
y_train_t = torch.tensor(np.array(y_train).reshape(-1, 1), dtype=torch.float32)
y_test_t = torch.tensor(np.array(y_test).reshape(-1, 1), dtype=torch.float32)
ticket_price_t = torch.tensor(ticket_price_processed, dtype=torch.float32, requires_grad=True)
user_input_t = torch.tensor(user_input_processed, dtype=torch.float32)

class Chanakya(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(7, 4)
        self.layer2 = nn.Linear(4, 2)
        self.layer3 = nn.Linear(2, 1)

    def forward(self, x):
        x = torch.sigmoid(self.layer1(x))
        x = torch.sigmoid(self.layer2(x))
        x = torch.sigmoid(self.layer3(x))

        return x

def custom_loss_function(y_pred, y_true, ticket_price, penalty = 1.0):
    mse = nn.MSELoss()(y_true, y_pred)
    
    grad_all = torch.autograd.grad(
        outputs=y_pred.sum(),
        inputs=ticket_price,
        create_graph = True
    )[0]

    dQ_dP = grad_all[:, price_idx:price_idx+1]

    custom_loss = torch.mean(torch.relu(dQ_dP) ** 2)

    return mse + (penalty * custom_loss)

model = Chanakya()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(10):
    optimizer.zero_grad()
    x_train_t.requires_grad_(True)
    outputs = model(x_train_t)
    error = custom_loss_function(outputs, y_train_t, x_train_t)
    error.backward()
    optimizer.step()

model.eval()
y_pred_t = model(user_input_t)
y_pred_np = y_pred_t.detach().numpy()

st.write(f'Occupancy rate is {y_pred_np[0][0]}')

