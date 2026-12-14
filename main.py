import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize as optimize


#------------------------------------------------------
# data 
nu = 1.5e-5 # m^2/s
h = 0.1 # m
Re_etoile = 5185.897
rho = 1.225 # kg/m^3

u_etoile = Re_etoile * nu / h #m/s
print("u_etoile = ", u_etoile)
tau_0 = rho * u_etoile**2
print("tau_0 = ", tau_0)
dP_dx = - tau_0 / h
print("dP/dx = ",dP_dx)
l_etoile = nu * np.sqrt(rho/ (- h * dP_dx))
print("l_etoile", l_etoile)


data = np.loadtxt("LM_Channel_5200_prof.txt", skiprows=82)
y_delta = data[:, 0]
y_plus = data[:, 1]
u  = data[:, 2]
du_dy = data[:, 3]
w = data[:, 4]
pressure = data[:, 5]
u_prime_2 = data[:, 6]
v_prime_2 = data[:, 7]
w_prime_2 = data[:, 8]
u_prime_v_prime = data[:, 9]
u_prime_w_prime = data[:, 10]
v_prime_w_prime = data[:, 11]
k = data[:, 12]
production = data[:, 13]
transport_turbulent = data[:, 14]
viscous_transport = data[:, 15]
pressure_strain = data[:, 16]
pressure_transport = data[:, 17]
viscous_dissipation = data[:, 18]
balance = data[:, 19]

#-------------------------- DNS ----------------------------


U_d = np.trapezoid(u, y_delta)
u_max = np.max(u)
print("U_d = ", U_d)
print("u_max = ", u_max)
print("U_d/u_etoile", U_d/u_etoile)
Re = U_d * h / nu
print( "Re =", Re )

U_d_u_etoile_approx = 2.5 * (np.log(Re_etoile) - 1) + 5

print("U_d/u_etoile approx ", U_d_u_etoile_approx)
print("U_d_approx =", U_d_u_etoile_approx * u_etoile)

plt.figure()
plt.plot(u, y_delta, color = "blue", linewidth = 1.5 )
plt.ylabel(r"$Position \; x \; (m)$")
plt.xlabel(r"$Vitesse \, moyenne\; (m\,s^{-1})$")
plt.grid()
plt.savefig('img_DNS/vitesse_moyenne.png')
plt.close()

#-------------------------- RANS ----------------------------

data_production_of_k = np.genfromtxt('fichiers_xy/production_of_k.xy', skip_header=4, skip_footer=1)

production_of_k_1 = data_production_of_k[:, 0]
production_of_k_2 = data_production_of_k[:, 1]

plt.figure()
plt.plot(production_of_k_1, production_of_k_2, color = "blue", linewidth = 1.5 )
plt.xlabel(r"$production \, of \, k \; (kg\,m^{-1}s^{-3})$")
plt.ylabel(r"$Position \; x \; (m)$")
plt.grid()
plt.savefig('img_RANS/production_of_k.png')
plt.close()


data_turbulent_dissipation_rate = np.genfromtxt('fichiers_xy/turbulent_dissipation_rate.xy', skip_header=4, skip_footer=1)

turbulent_dissipation_rate_1 = data_turbulent_dissipation_rate[:, 0]
turbulent_dissipation_rate_2 = data_turbulent_dissipation_rate[:, 1]

plt.figure()
plt.plot(turbulent_dissipation_rate_1, turbulent_dissipation_rate_2, color = "blue", linewidth = 1.5 )
plt.xlabel(r"$Epsilon \; (m^2s^{-3})$")
plt.ylabel(r"$Position \; x \; (m)$")
plt.grid()
plt.savefig('img_RANS/turbulent_dissipation_rate.png')
plt.close()


data_turbulent_kinetic_energy = np.genfromtxt('fichiers_xy/turbulent_kinetic_energy.xy', skip_header=4, skip_footer=1)

turbulent_kinetic_energy_1 = data_turbulent_kinetic_energy[:, 0]
turbulent_kinetic_energy_2 = data_turbulent_kinetic_energy[:, 1]

plt.figure()
plt.plot(turbulent_kinetic_energy_1, turbulent_kinetic_energy_2, color = "blue", linewidth = 1.5 )
plt.xlabel(r"$K \; (m^2s^{-2})$")
plt.ylabel(r"$Position \; x \; (m)$")
plt.grid()
plt.savefig('img_RANS/turbulent_kinetic_energy.png')
plt.close()

data_turbulent_viscosity = np.genfromtxt('fichiers_xy/turbulent_viscosity.xy', skip_header=4, skip_footer=1)

turbulent_viscosity_1 = data_turbulent_viscosity[:, 0]
turbulent_viscosity_2 = data_turbulent_viscosity[:, 1]

plt.figure()
plt.plot(turbulent_viscosity_1, turbulent_viscosity_2, color = "blue", linewidth = 1.5 )
plt.xlabel(r"$turbulent \, viscosity \; (kg\,m^{-1}s^{-1})$")
plt.ylabel(r"$Position \; x \; (m)$")
plt.grid()
plt.savefig('img_RANS/turbulent_viscosity.png')
plt.close()


data_xvelocity = np.genfromtxt('fichiers_xy/xvelocity.xy', skip_header=4, skip_footer=1)

xvelocity_1 = data_xvelocity[:, 0]
xvelocity_2 = data_xvelocity[:, 1]

plt.figure()
plt.plot(xvelocity_1, xvelocity_2, color = "blue", linewidth = 1.5 )
plt.xlabel(r"$Vitesse \, moyenne \; (m\,s^{-1})$")
plt.ylabel(r"$Position \; x \; (m)$")
plt.grid()
plt.savefig('img_RANS/xvelocity.png')
plt.close()

#-------------------------------- Comparaison ----------------------

plt.figure()
plt.plot(xvelocity_1, xvelocity_2/h, color = "blue", linewidth = 1 , label = "RANS")
plt.plot(u, y_delta, color = "red", linewidth = 1 , label = "DNS")
plt.ylabel(r"$Position \; x \; (m)$")
plt.xlabel(r"$Vitesse \, moyenne\; (m\,s^{-1})$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/vitesse_moyenne.png')
plt.close()

