#TDM Turbulence 1
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("img_COMP", exist_ok=True)
os.makedirs("img_RANS", exist_ok=True)

dossier_xy_RANS_k_epsilon = "fichiers_xy_rans_k_epsilon_8m"
dossier_xy_RANS_k_omega = "fichiers_xy_rans_k_omega_8m_maillage_opti"

#------------------------- Data ---------------------------------

nu = 1.5e-5 # m^2/s
h = 0.1 # m
Re_etoile = 5185.897
rho = 1.225 # kg/m^3

# ------------------- Longueur de mélange ---------------------

U_etoile = Re_etoile * nu / h # vitesse de frottement (m/s)
print("U_etoile = ", U_etoile)
tau_0 = rho * U_etoile**2
dP_dx = - tau_0 / h
l_etoile = nu * np.sqrt(rho/ (- h * dP_dx))
print("l_etoile", l_etoile)

kappa = 0.4
B = 5

y_plus_lm = np.logspace(np.log10(30), np.log10(Re_etoile), 200) # y^+ > 30
U_plus_lm = np.log(y_plus_lm) / kappa + B           # loi log
nu_t_plus_lm = kappa * y_plus_lm                    # nu_t = kappa y u*
P_plus_lm = 1 / (kappa * y_plus_lm)                 # P = u*^3 / (kappa y) = epsilon

# -------------------------- DNS ----------------------------

data = np.loadtxt("LM_Channel_5200_prof.txt", skiprows=82)
y_delta = data[:, 0]
y_plus = data[:, 1]
U_plus = data[:, 2]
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

U = U_plus * U_etoile
U_d = np.trapezoid(np.append(U, U[-1]), np.append(y_delta, 1.0))    # vitesse débitante (U_m = U_d) (m/s)
U_max = np.max(U)
print("Vitesse débitante U_d_DNS = U_m_DNS = ", U_d, "m/s")
print("U_max_DNS = ", U_max)
print("U_d/u_etoile_DNS", U_d/U_etoile)
Re = U_d * h / nu
print( "Re_DNS =", Re )

U_d_approx = (2.5 * (np.log(Re_etoile) - 1) + 5) * U_etoile

print("U_d_approx_DNS =", U_d_approx)

#-------------------------- RANS ----------------------------

# Vitesse moyenne

data_xvelocity_rans_k_epsilon = np.genfromtxt(dossier_xy_RANS_k_epsilon + '/x_velocity.xy', skip_header=4, skip_footer=1)
data_xvelocity_rans_k_omega = np.genfromtxt(dossier_xy_RANS_k_omega + '/x_velocity.xy', skip_header=4, skip_footer=1)

u_rans_k_epsilon = data_xvelocity_rans_k_epsilon[:, 0]
y_rans_k_epsilon = data_xvelocity_rans_k_epsilon[:, 1]

u_rans_k_omega = data_xvelocity_rans_k_omega[:, 0]
y_rans_k_omega = data_xvelocity_rans_k_omega[:, 1]

y_plus_rans_k_epsilon = y_rans_k_epsilon / l_etoile
U_plus_rans_k_epsilon = u_rans_k_epsilon / U_etoile

y_plus_rans_k_omega = y_rans_k_omega / l_etoile
U_plus_rans_k_omega = u_rans_k_omega / U_etoile

plt.figure()
plt.plot(y_rans_k_epsilon, U_plus_rans_k_epsilon, color = "blue", linewidth = 1.5, label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega, U_plus_rans_k_omega, color = "orange", linewidth = 1.5, label = r"RANS $k-\omega$")
plt.xlabel(r"$y$")
plt.ylabel(r"$U^+$")
plt.legend()
plt.grid()
plt.savefig('img_RANS/rans_vitesse_moyenne.png')
plt.close()

# Viscosité turbulente

data_turbulent_viscosity_rans_k_epsilon = np.genfromtxt(dossier_xy_RANS_k_epsilon + '/turbulent_viscosity.xy', skip_header=4, skip_footer=1)
data_turbulent_viscosity_rans_k_omega = np.genfromtxt(dossier_xy_RANS_k_omega + '/turbulent_viscosity.xy', skip_header=4, skip_footer=1)

turbulent_viscosity_rans_k_epsilon = data_turbulent_viscosity_rans_k_epsilon[:, 0]
nu_t_rans_k_epsilon = turbulent_viscosity_rans_k_epsilon / rho         # Fluent donne mu_t (kg/m/s) -> nu_t (m^2/s)
nu_t_plus_rans_k_epsilon = nu_t_rans_k_epsilon / nu

turbulent_viscosity_rans_k_omega = data_turbulent_viscosity_rans_k_omega[:, 0]
nu_t_rans_k_omega = turbulent_viscosity_rans_k_omega / rho         # Fluent donne mu_t (kg/m/s) -> nu_t (m^2/s)
nu_t_plus_rans_k_omega = nu_t_rans_k_omega / nu

plt.figure()
plt.plot(y_rans_k_epsilon, nu_t_plus_rans_k_epsilon, color = "blue", linewidth = 1 , label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega, nu_t_plus_rans_k_omega, color = "orange", linewidth = 1 , label = r"RANS $k-\omega$")
plt.xlabel(r"$y$")
plt.ylabel(r"$\nu_t^+$")
plt.legend()
plt.grid()
plt.savefig('img_RANS/rans_viscosite_turbulente.png')
plt.close()

# Énergie cinétique turbulente

data_turbulent_kinetic_energy_rans_k_epsilon = np.genfromtxt(dossier_xy_RANS_k_epsilon + '/turbulent_kinetic_energy.xy', skip_header=4, skip_footer=1)
data_turbulent_kinetic_energy_rans_k_omega = np.genfromtxt(dossier_xy_RANS_k_omega + '/kinetic_energy.xy', skip_header=4, skip_footer=1)

k_rans_k_epsilon = data_turbulent_kinetic_energy_rans_k_epsilon[:, 0]
k_plus_rans_k_epsilon = k_rans_k_epsilon / U_etoile**2

k_rans_k_omega = data_turbulent_kinetic_energy_rans_k_omega[:, 0]
k_plus_rans_k_omega = k_rans_k_omega / U_etoile**2

plt.figure()
plt.plot(y_rans_k_epsilon, k_plus_rans_k_epsilon, color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega, k_plus_rans_k_omega, color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.xlabel(r"$y$")
plt.ylabel(r"$k^+ = k/u_*^2$")
plt.legend()
plt.grid()
plt.savefig('img_RANS/rans_energie_cinetique_turbulente.png')
plt.close()

# Tau de Dissipation

data_turbulent_dissipation_rate_rans_k_epsilon = np.genfromtxt(dossier_xy_RANS_k_epsilon + '/turbulent_dissipation_rate.xy', skip_header=4, skip_footer=1)
data_turbulent_dissipation_rate_rans_k_omega = np.genfromtxt(dossier_xy_RANS_k_omega + '/turbulent_dissipation_rate.xy', skip_header=4, skip_footer=1)

eps_rans_k_epsilon = data_turbulent_dissipation_rate_rans_k_epsilon[:, 0]
eps_plus_rans_k_epsilon = eps_rans_k_epsilon * nu / U_etoile**4

eps_rans_k_omega = data_turbulent_dissipation_rate_rans_k_omega[:, 0]
eps_plus_rans_k_omega = eps_rans_k_omega * nu / U_etoile**4

plt.figure()
plt.plot(y_rans_k_epsilon, eps_plus_rans_k_epsilon, color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega, eps_plus_rans_k_omega, color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.xlabel(r"$y$")
plt.ylabel(r"$\varepsilon^+ = \varepsilon \nu / u_*^4$")
plt.legend()
plt.grid()
plt.savefig('img_RANS/rans_tau_dissipation.png')
plt.close()

# Tau de Production

data_production_of_k_rans_k_epsilon = np.genfromtxt(dossier_xy_RANS_k_epsilon + '/production_of_k.xy', skip_header=4, skip_footer=1)
data_production_of_k_rans_k_omega = np.genfromtxt(dossier_xy_RANS_k_omega + '/production_of_k.xy', skip_header=4, skip_footer=1)

P_rans_k_epsilon = data_production_of_k_rans_k_epsilon[:, 0]/ rho # Fluent donne rho*P (kg/m/s^3) -> P (m^2/s^3)
P_plus_rans_k_epsilon = P_rans_k_epsilon * nu / U_etoile**4

P_rans_k_omega = data_production_of_k_rans_k_omega[:, 0]/ rho # Fluent donne rho*P (kg/m/s^3) -> P (m^2/s^3)
P_plus_rans_k_omega = P_rans_k_omega * nu / U_etoile**4

plt.figure()
plt.plot(y_rans_k_epsilon, P_plus_rans_k_epsilon, color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega, P_plus_rans_k_omega, color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.xlabel(r"$y$")
plt.ylabel(r"$P^+ = P \nu / u_*^4$")
plt.legend()
plt.grid()
plt.savefig('img_RANS/rans_tau_production.png')
plt.close()

# Contraintes turbulente (u'v')

moins_uv_plus_rans_k_epsilon = np.sqrt(nu_t_rans_k_epsilon * P_rans_k_epsilon) / U_etoile**2   # -u'v' = nu_t dU/dy et P = nu_t (dU/dy)^2
moins_uv_plus_rans_k_omega = np.sqrt(nu_t_rans_k_omega * P_rans_k_omega) / U_etoile**2   # -u'v' = nu_t dU/dy et P = nu_t (dU/dy)^2

plt.figure()
plt.plot(y_rans_k_epsilon, moins_uv_plus_rans_k_epsilon, color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega, moins_uv_plus_rans_k_omega, color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.xlabel(r"$y$")
plt.ylabel(r"$-\overline{u'v'}^+$")
plt.legend()
plt.grid()
plt.savefig('img_RANS/rans_u_prime_v_prime.png')
plt.close()


#-------------------------------- Comparaison y plus ----------------------

# Vitesse moyenne

plt.figure()
plt.plot(y_plus, U_plus, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_plus_rans_k_epsilon[1:], U_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_plus_rans_k_omega[1:], U_plus_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.plot(y_plus_lm, U_plus_lm, color = "green", linewidth = 1, linestyle = "--", label = "Longueur de mélange")
plt.xscale("log")
plt.xlim(1, Re_etoile)
plt.xlabel(r"$y^+$")
plt.ylabel(r"$U^+ = U/u_*$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_vitesse_moyenne_y_plus.png')
plt.close()

# Viscosité turbulente

nu_t_plus_dns = - u_prime_v_prime / du_dy

plt.figure()
plt.plot(y_plus, nu_t_plus_dns, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_plus_rans_k_epsilon[1:], nu_t_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1 , label = r"RANS $k-\varepsilon$")
plt.plot(y_plus_rans_k_omega[1:], nu_t_plus_rans_k_omega[1:], color = "orange", linewidth = 1 , label = r"RANS $k-\omega$")
plt.plot(y_plus_lm, nu_t_plus_lm, color = "green", linewidth = 1, linestyle = "--", label = "Longueur de mélange")
plt.xscale("log")
plt.xlim(1, Re_etoile)
plt.yscale("log")
plt.ylim(1e-2, 1e4)
plt.xlabel(r"$y^+$")
plt.ylabel(r"$\nu_t^+$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_viscosite_turbulente_y_plus.png')
plt.close()

# Variances de la vitesse

variance_plus_rans_k_epsilon = 2/3 * k_plus_rans_k_epsilon
variance_plus_rans_k_omega = 2/3 * k_plus_rans_k_omega

plt.figure()
plt.plot(y_plus, u_prime_2, color = "red", linewidth = 1, label = r"DNS $\overline{u'u'}^+$")
plt.plot(y_plus, v_prime_2, color = "red", linewidth = 1, linestyle = "--", label = r"DNS $\overline{v'v'}^+$")
plt.plot(y_plus, w_prime_2, color = "red", linewidth = 1, linestyle = "-.", label = r"DNS $\overline{w'w'}^+$")
plt.plot(y_plus_rans_k_epsilon[1:], variance_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$ : $2k^+/3$")
plt.plot(y_plus_rans_k_omega[1:], variance_plus_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$ : $2k^+/3$")
plt.xscale("log")
plt.xlim(1, Re_etoile)
plt.xlabel(r"$y^+$")
plt.ylabel(r"$\overline{u_i'u_i'}^+$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_variances_y_plus.png')
plt.close()

# u'v'

plt.figure()
plt.plot(y_plus, - u_prime_v_prime, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_plus_rans_k_epsilon[1:], moins_uv_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_plus_rans_k_omega[1:], moins_uv_plus_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.plot(y_plus_lm, np.ones_like(y_plus_lm), color = "green", linewidth = 1, linestyle = "--", label = "Longueur de mélange")
plt.xscale("log")
plt.xlim(1, Re_etoile)
plt.ylim(0, 1.2)
plt.xlabel(r"$y^+$")
plt.ylabel(r"$-\overline{u'v'}^+$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_u_prime_v_prime_y_plus.png')
plt.close()

# Énergie cinétique turbulente (la longueur de mélange ne donne pas k)

plt.figure()
plt.plot(y_plus, k, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_plus_rans_k_epsilon[1:], k_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_plus_rans_k_omega[1:], k_plus_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.xscale("log")
plt.xlim(1, Re_etoile)
plt.xlabel(r"$y^+$")
plt.ylabel(r"$k^+ = k/u_*^2$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_energie_cinetique_turbulente_y_plus.png')
plt.close()

# Dissipation

plt.figure()
plt.plot(y_plus, viscous_dissipation, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_plus_rans_k_epsilon[1:], eps_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_plus_rans_k_omega[1:], eps_plus_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.plot(y_plus_lm, P_plus_lm, color = "green", linewidth = 1, linestyle = "--", label = "Longueur de mélange")
plt.xscale("log")
plt.xlim(1, Re_etoile)
plt.yscale("log")
plt.ylim(1e-4, 1)
plt.xlabel(r"$y^+$")
plt.ylabel(r"$\varepsilon^+ = \varepsilon \nu / u_*^4$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_dissipation_y_plus.png')
plt.close()

# Production

plt.figure()
plt.plot(y_plus, production, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_plus_rans_k_epsilon[1:], P_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_plus_rans_k_omega[1:], P_plus_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.plot(y_plus_lm, P_plus_lm, color = "green", linewidth = 1, linestyle = "--", label = "Longueur de mélange")
plt.xscale("log")
plt.xlim(1, Re_etoile)
plt.yscale("log")
plt.ylim(1e-4, 1)
plt.xlabel(r"$y^+$")
plt.ylabel(r"$P^+ = P \nu / u_*^4$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_production_y_plus.png')
plt.close()

# Rapport production / dissipation

P_sur_eps_dns = production / viscous_dissipation
P_sur_eps_rans_k_epsilon = P_rans_k_epsilon / eps_rans_k_epsilon
P_sur_eps_rans_k_omega = P_rans_k_omega / eps_rans_k_omega

plt.figure()
plt.plot(y_plus, P_sur_eps_dns, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_plus_rans_k_epsilon[1:], P_sur_eps_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_plus_rans_k_omega[1:], P_sur_eps_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.plot(y_plus_lm, np.ones_like(y_plus_lm), color = "green", linewidth = 1, linestyle = "--", label = "Longueur de mélange")
plt.xscale("log")
plt.xlim(1, Re_etoile)
plt.ylim(0, 2)
plt.xlabel(r"$y^+$")
plt.ylabel(r"$P / \varepsilon$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_rapport_production_dissipation_y_plus.png')
plt.close()

#-------------------------------- Comparaison en y/h ----------------------

# Vitesse moyenne

plt.figure()
plt.plot(y_delta, U_plus, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_rans_k_epsilon[1:] / h, U_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega[1:] / h, U_plus_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.plot(y_plus_lm / Re_etoile, U_plus_lm, color = "green", linewidth = 1, linestyle = "--", label = "Longueur de mélange")
plt.xlim(0, 1)
plt.xlabel(r"$y/h$")
plt.ylabel(r"$U^+ = U/u_*$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_vitesse_moyenne_y_h.png')
plt.close()

# Viscosité turbulente

plt.figure()
plt.plot(y_delta, nu_t_plus_dns, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_rans_k_epsilon[1:] / h, nu_t_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1 , label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega[1:] / h, nu_t_plus_rans_k_omega[1:], color = "orange", linewidth = 1 , label = r"RANS $k-\omega$")
plt.plot(y_plus_lm / Re_etoile, nu_t_plus_lm, color = "green", linewidth = 1, linestyle = "--", label = "Longueur de mélange")
plt.xlim(0, 1)
plt.yscale("log")
plt.ylim(1e-2, 1e4)
plt.xlabel(r"$y/h$")
plt.ylabel(r"$\nu_t^+$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_viscosite_turbulente_y_h.png')
plt.close()

# Variances de la vitesse

plt.figure()
plt.plot(y_delta, u_prime_2, color = "red", linewidth = 1, label = r"DNS $\overline{u'u'}^+$")
plt.plot(y_delta, v_prime_2, color = "red", linewidth = 1, linestyle = "--", label = r"DNS $\overline{v'v'}^+$")
plt.plot(y_delta, w_prime_2, color = "red", linewidth = 1, linestyle = "-.", label = r"DNS $\overline{w'w'}^+$")
plt.plot(y_rans_k_epsilon[1:] / h, variance_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$ : $2k^+/3$")
plt.plot(y_rans_k_omega[1:] / h, variance_plus_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$ : $2k^+/3$")
plt.xlim(0, 1)
plt.xlabel(r"$y/h$")
plt.ylabel(r"$\overline{u_i'u_i'}^+$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_variances_y_h.png')
plt.close()

# u'v'

plt.figure()
plt.plot(y_delta, - u_prime_v_prime, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_rans_k_epsilon[1:] / h, moins_uv_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega[1:] / h, moins_uv_plus_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.plot(y_plus_lm / Re_etoile, np.ones_like(y_plus_lm), color = "green", linewidth = 1, linestyle = "--", label = "Longueur de mélange")
plt.plot(y_delta, 1 - y_delta, color = "gray", linewidth = 1, linestyle = ":", label = r"Écoulement établi : $1 - y/h$")
plt.xlim(0, 1)
plt.xlabel(r"$y/h$")
plt.ylabel(r"$-\overline{u'v'}^+$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_u_prime_v_prime_y_h.png')
plt.close()

# Énergie cinétique turbulente

plt.figure()
plt.plot(y_delta, k, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_rans_k_epsilon[1:] / h, k_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega[1:] / h, k_plus_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.xlim(0, 1)
plt.xlabel(r"$y/h$")
plt.ylabel(r"$k^+ = k/u_*^2$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_energie_cinetique_turbulente_y_h.png')
plt.close()

# Dissipation

plt.figure()
plt.plot(y_delta, viscous_dissipation, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_rans_k_epsilon[1:] / h, eps_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega[1:] / h, eps_plus_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.plot(y_plus_lm / Re_etoile, P_plus_lm, color = "green", linewidth = 1, linestyle = "--", label = "Longueur de mélange")
plt.xlim(0, 1)
plt.yscale("log")
plt.ylim(1e-4, 1)
plt.xlabel(r"$y/h$")
plt.ylabel(r"$\varepsilon^+ = \varepsilon \nu / u_*^4$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_dissipation_y_h.png')
plt.close()

# Production

plt.figure()
plt.plot(y_delta, production, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_rans_k_epsilon[1:] / h, P_plus_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega[1:] / h, P_plus_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.plot(y_plus_lm / Re_etoile, P_plus_lm, color = "green", linewidth = 1, linestyle = "--", label = "Longueur de mélange")
plt.xlim(0, 1)
plt.yscale("log")
plt.ylim(1e-4, 1)
plt.xlabel(r"$y/h$")
plt.ylabel(r"$P^+ = P \nu / u_*^4$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_production_y_h.png')
plt.close()

# Rapport production / dissipation

plt.figure()
plt.plot(y_delta, P_sur_eps_dns, color = "red", linewidth = 1, label = "DNS")
plt.plot(y_rans_k_epsilon[1:] / h, P_sur_eps_rans_k_epsilon[1:], color = "blue", linewidth = 1, label = r"RANS $k-\varepsilon$")
plt.plot(y_rans_k_omega[1:] / h, P_sur_eps_rans_k_omega[1:], color = "orange", linewidth = 1, label = r"RANS $k-\omega$")
plt.plot(y_plus_lm / Re_etoile, np.ones_like(y_plus_lm), color = "green", linewidth = 1, linestyle = "--", label = "Longueur de mélange")
plt.xlim(0, 1)
plt.ylim(0, 2)
plt.xlabel(r"$y/h$")
plt.ylabel(r"$P / \varepsilon$")
plt.legend()
plt.grid()
plt.savefig('img_COMP/comp_rapport_production_dissipation_y_h.png')
plt.close()