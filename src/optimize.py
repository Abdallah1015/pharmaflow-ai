import pulp

def optimize_order(forecast_30_days, current_stock, holding_cost_per_unit=50, stockout_cost_per_unit=500, ordering_cost=2000, max_storage=500):
    prob = pulp.LpProblem("Pharmacy_Order", pulp.LpMinimize)
    order_qty = pulp.LpVariable("order_qty", lowBound=0, cat='Integer')
    
    prob += ordering_cost + holding_cost_per_unit * order_qty
    prob += current_stock + order_qty >= forecast_30_days
    prob += current_stock + order_qty <= max_storage
    
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    return int(pulp.value(order_qty))

if __name__ == "__main__":
    print("For forecast 400, stock 100, order:", optimize_order(400, 100))
    print("For forecast 200, stock 180, order:", optimize_order(200, 180))