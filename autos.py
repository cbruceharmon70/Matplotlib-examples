# \brucedu\py4433_1\demos\autos.py, B. Harmon 7/6/2020
import pandas as pd
import matplotlib.pyplot as plt

makes = ['Toyota', 'VW', 'Ford', 'Dodge', 'Acura']
units_sold = [400, 300, 350, 250, 200]     # totals 1500
explode=(0,0,0.1,0,0)                      # not needed

df = pd.DataFrame({'makes':makes, 'units_sold':units_sold})

fig,ax=plt.subplots(1,2,figsize=(10,5))

ax[0].pie(units_sold,labels=makes,explode=explode,
  autopct='%1.1f%%')
ax[0].set_title('Car Unit Sales Record')
ax[0].axis('equal')

ax[1].pie(units_sold,labels=makes,explode=explode,
  autopct=lambda p: '{:.0f}'.format(p * sum(units_sold) / 100.0))
ax[1].set_title('Car Unit Sales Record')
ax[1].axis('equal')
plt.show()

fig,ax=plt.subplots(1,2,figsize=(10,5))
ax[0].barh(df['makes'], df['units_sold'])
ax[0].set_title('Car Unit Sales Record')
ax[0].set_xlabel('units_sold')
ax[0].set_ylabel('makes')
plt.xticks(range(len(df)), df['makes'],rotation=35)

ax[1].bar( range(len(df)), df['units_sold'])
ax[1].set_title('Car Unit Sales Record')
ax[1].set_ylabel('units_sold')
ax[1].set_xlabel('makes')
plt.tight_layout()
plt.show()
