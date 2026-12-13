import matplotlib.pyplot as plt
import numpy as np

g=9.81
v=15
theta=np.linspace(0, np.pi/2, 10)

t=np.linspace(0,3.5,100)
h=v*t*np.sin(theta[:, np.newaxis]) - 0.5*g*t**2

plt.plot(t, h.T)
plt.xlabel("Time (s)")
plt.ylabel("Height (m)")
plt.title("Projectile Motion")
plt.ylim(0,15)
plt.show()
