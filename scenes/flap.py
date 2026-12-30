# µm, m/s, K
size(x=100, y=100)
fluid(air)
mesh(0.6)

polygon("wing", [(20, 50), (26, 53.5), (36, 54), (52, 51), (52, 49.5), (30, 48.5)], round=0.8)
polygon("flap", [(53.5, 50.5), (66, 48.5), (54, 48.5)], round=0.4)
action("flap", key="f", turn=-30, about=(53.5, 49.5), over=80)      # F: down, and back

wind(200)
