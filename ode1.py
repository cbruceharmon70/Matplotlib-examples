# ode1.py, B. Harmon 2/8/2026 from 3/19/2024 effort
# Numerical integration via Euler's method
#   of first order ODE dy/dt = a*y where a is a constant
# Initial condition is y[tmin] = A
# The rate of change is proportional to the amount on hand
# The exact solution is y(t) = A*exp(a*t)
# Exponential decay when a < 0 and where time constant tau = - 1/a
# Exponential growth when a > 0, flat when a = 0

import numpy as np
import matplotlib.pyplot as plt

def compute_plot(a):
    A = 80                      # Also the given IC y[tmin]

    tmin=0; tmax=50; npts=10001
    dt = (tmax-tmin) / (npts-1)
    t = np.linspace(tmin, tmax, npts)
    ye = A*np.exp(a*t)          # Expected solution
    y  = np.zeros(npts)         # initialize y(t)
    yp = np.zeros(npts)         # initialize dy/dt

    y[0] = A                    # IC given
    yp[0] = a*A

    for i in range(1,npts):
        yp[i] = a*y[i-1]
        y[i] = y[i-1] + dt*yp[i]

    # Note that the computed solution should lie on top of the expected

    fig,ax=plt.subplots(nrows=1,ncols=1,figsize=(12, 7))
    ax.plot(t,ye, color='b', label='Expected solution')
    ax.plot(t,y,  color='r', label='Computed solution')
    ax.plot(t,yp, color='k', label='Derivative of y(t)')
    ax.set_title('Solution to first order ODE')
    ax.set_xlabel('Time t in seconds')
    ax.set_ylabel('Amount y in kilograms')
    ax.legend(loc=0)
    ax.grid()
    plt.show()

if __name__ == "__main__":
    for a in [-0.10, 0.10]:
        compute_plot(a)
