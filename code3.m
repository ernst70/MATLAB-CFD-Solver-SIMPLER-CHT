clc;
clear;
close all;

% 1. Physical, Geometric, and Computational Parameters
Lx = 0.15;          % Total domain length (15 cm)
Hz = 0.16;          % Total domain height (16 cm)

% Adjusted Catalyst Geometry (Centered inside the domain)
x_cat_start = 0.07; x_cat_end = 0.08; % 1 cm thickness
z_cat_start = 0.07; z_cat_end = 0.09; % 2 cm height

% Fluid Phase Properties (Air at 25 degrees Celsius)
rho_f = 1.2;        % Density (kg/m^3)
mu_f = 1.84e-5;     % Dynamic viscosity (Pa.s)
Cp_f = 1005;        % Specific heat capacity (J/kg.K)
k_f = 0.026;        % Fluid thermal conductivity (W/m.K)

% Solid Phase Properties (Catalyst)
k_s = 1.5;          % Solid thermal conductivity (W/m.K)
q_dot = 1000;       % Volumetric heat generation rate (W/m^3)

% Free Stream Conditions
U_inf = 2.0;        % Inlet velocity (m/s)
T_inf = 25.0;       % Inlet temperature (C)

Nx = 60;            % Number of nodes in X direction
Nz = 64;            % Number of nodes in Z direction
dx = Lx / (Nx-1);
dz = Hz / (Nz-1);

x = linspace(0, Lx, Nx);
z = linspace(0, Hz, Nz);
[X, Z] = meshgrid(x, z); 

% 3. Solid Phase Masking (Unified Domain Mask)
is_solid = (X >= x_cat_start & X <= x_cat_end) & (Z >= z_cat_start & Z <= z_cat_end);

% 4. Memory Allocation & Initialization
u = U_inf * ones(Nz, Nx);  % Horizontal velocity component
v = zeros(Nz, Nx);        % Vertical velocity component
p = zeros(Nz, Nx);        % Static pressure
T = T_inf * ones(Nz, Nx);  % Temperature field

% Intermediate variables for SIMPLER algorithm
u_hat = zeros(Nz, Nx); v_hat = zeros(Nz, Nx);
u_star = zeros(Nz, Nx); v_star = zeros(Nz, Nx);

% Under-Relaxation Factors
alpha_u = 0.5; 
alpha_p = 0.5;
alpha_T = 0.9;

% Iteration Controls
max_iter = 500;
tolerance = 1e-5;

% History arrays for convergence tracking
res_u_hist = zeros(max_iter, 1);
res_v_hist = zeros(max_iter, 1);
res_p_hist = zeros(max_iter, 1);
res_T_hist = zeros(max_iter, 1);

% 5. Main Numerical Loop (SIMPLER & Energy Coupling)
fprintf('Starting numerical simulation for flow and conjugate heat transfer...\n');

for iter = 1:max_iter
    u_old = u; v_old = v; p_old = p; T_old = T;
    d_P = dz / (rho_f * U_inf); 
    
    % a) Calculate Hat Velocities
    for j = 2:Nz-1
        for i = 2:Nx-1
            if is_solid(j,i)
                u_hat(j,i) = 0; v_hat(j,i) = 0; % No-slip condition inside solid
            else
                F_e = rho_f * u(j,i) * dz;   D_e = mu_f * dz / dx;
                F_w = rho_f * u(j,i-1) * dz; D_w = mu_f * dz / dx;
                F_n = rho_f * v(j,i) * dx;   D_n = mu_f * dx / dz;
                F_s = rho_f * v(j-1,i) * dx; D_s = mu_f * dx / dz;
                
                % Upwind Scheme
                a_E = max(-F_e, 0) + D_e; a_W = max(F_w, 0) + D_w;
                a_N = max(-F_n, 0) + D_n; a_S = max(F_s, 0) + D_s;
                a_P = a_E + a_W + a_N + a_S + (F_e - F_w) + (F_n - F_s);
                
                u_hat(j,i) = (a_E*u(j,i+1) + a_W*u(j,i-1) + a_N*u(j+1,i) + a_S*u(j-1,i)) / a_P;
                v_hat(j,i) = (a_E*v(j,i+1) + a_W*v(j,i-1) + a_N*v(j+1,i) + a_S*v(j-1,i)) / a_P;
            end
        end
    end
    
    % b) Solve Pressure Equation
    for j = 2:Nz-1
        for i = 2:Nx-1
            if ~is_solid(j,i)
                b_R = rho_f * (u_hat(j,i-1) - u_hat(j,i)) * dz + rho_f * (v_hat(j-1,i) - v_hat(j,i)) * dx;
                p(j,i) = (p(j,i+1) + p(j,i-1) + p(j+1,i) + p(j-1,i))/4 + b_R/(4*d_P);
            end
        end
    end
    p = alpha_p * p + (1-alpha_p) * p_old; 
    
    % c) Calculate Starred Velocities
    for j = 2:Nz-1
        for i = 2:Nx-1
            if is_solid(j,i)
                u_star(j,i) = 0; v_star(j,i) = 0;
            else
                u_star(j,i) = u_hat(j,i) - d_P * (p(j,i+1) - p(j,i));
                v_star(j,i) = v_hat(j,i) - d_P * (p(j+1,i) - p(j,i));
            end
        end
    end
    
    % d) Update Velocity Field with Under-Relaxation
    u = alpha_u * u_star + (1-alpha_u) * u_old;
    v = alpha_u * v_star + (1-alpha_u) * v_old;
    
    % e) Boundary Conditions for Flow Field
    u(:, 1) = U_inf;  v(:, 1) = 0;              % Inlet
    u(:, Nx) = u(:, Nx-1); v(:, Nx) = v(:, Nx-1); % Outlet (Zero Gradient)
    u(1, :) = U_inf;  v(1, :) = 0;              % Bottom Far-Field
    u(Nz, :) = U_inf; v(Nz, :) = 0;             % Top Far-Field
    
    % f) Solve Unified Energy Equation
    for j = 2:Nz-1
        for i = 2:Nx-1
            % Harmonic mean for interface thermal conductivity
            if is_solid(j,i) && is_solid(j,i+1), k_e = k_s; elseif ~is_solid(j,i) && ~is_solid(j,i+1), k_e = k_f; else, k_e = 2*k_s*k_f/(k_s+k_f); end
            if is_solid(j,i) && is_solid(j,i-1), k_w = k_s; elseif ~is_solid(j,i) && ~is_solid(j,i-1), k_w = k_f; else, k_w = 2*k_s*k_f/(k_s+k_f); end
            if is_solid(j,i) && is_solid(j+1,i), k_n = k_s; elseif ~is_solid(j,i) && ~is_solid(j+1,i), k_n = k_f; else, k_n = 2*k_s*k_f/(k_s+k_f); end
            if is_solid(j,i) && is_solid(j-1,i), k_s_face = k_s; elseif ~is_solid(j,i) && ~is_solid(j-1,i), k_s_face = k_f; else, k_s_face = 2*k_s*k_f/(k_s+k_f); end
            
            D_e = k_e * dz / dx; D_w = k_w * dz / dx; D_n = k_n * dx / dz; D_s = k_s_face * dx / dz;
            
            % Convective Heat Fluxes (Active only in fluid phase)
            F_e = rho_f * Cp_f * u(j,i) * dz * (~is_solid(j,i));
            F_w = rho_f * Cp_f * u(j,i-1) * dz * (~is_solid(j,i));
            F_n = rho_f * Cp_f * v(j,i) * dx * (~is_solid(j,i));
            F_s = rho_f * Cp_f * v(j-1,i) * dx * (~is_solid(j,i));
            
            a_E = max(-F_e, 0) + D_e; a_W = max(F_w, 0) + D_w;
            a_N = max(-F_n, 0) + D_n; a_S = max(F_s, 0) + D_s;
            
            % Volumetric Heat Generation Source Term
            b_T = q_dot * dx * dz * is_solid(j,i);
            
            a_P = a_E + a_W + a_N + a_S + (F_e - F_w) + (F_n - F_s);
            
            T_new = (a_E*T(j,i+1) + a_W*T(j,i-1) + a_N*T(j+1,i) + a_S*T(j-1,i) + b_T) / a_P;
            T(j,i) = alpha_T * T_new + (1-alpha_T) * T_old(j,i);
        end
    end
    
    % Boundary Conditions for Temperature Field
    T(:, 1) = T_inf;    % Constant Inlet Temp
    T(:, Nx) = T(:, Nx-1); % Zero Gradient Outlet
    T(1, :) = T_inf;    % Bottom Free Stream
    T(Nz, :) = T_inf;   % Top Free Stream
    
    % g) Convergence Monitoring (Residuals)
    err_u = max(max(abs(u - u_old)));
    err_v = max(max(abs(v - v_old)));
    err_p = max(max(abs(p - p_old)));
    err_T = max(max(abs(T - T_old)));
    
    res_u_hist(iter) = err_u; res_v_hist(iter) = err_v;
    res_p_hist(iter) = err_p; res_T_hist(iter) = err_T;
    
    if mod(iter, 50) == 0 || iter == 1
        fprintf('Iteration %d -> Res_U: %.2e, Res_V: %.2e, Res_T: %.2e\n', iter, err_u, err_v, err_T);
    end
    
    if err_u < tolerance && err_v < tolerance && err_T < tolerance
        max_iter = iter;
        break;
    end
end
fprintf('Simulation completed successfully. Generating uniform journal-quality plots...\n');

% 6. Advanced Post-Processing & Visualization (Unified Color Harmonies)
X_cm = X * 100; Z_cm = Z * 100; 
V_mag = sqrt(u.^2 + v.^2);     

% Phase separation using NaN masks
T_fluid = T; T_fluid(is_solid) = NaN;
T_solid = T; T_solid(~is_solid) = NaN;
V_fluid = V_mag; V_fluid(is_solid) = NaN;

% Geometry box for the catalyst element
cat_box = [x_cat_start*100, z_cat_start*100, (x_cat_end-x_cat_start)*100, (z_cat_end-z_cat_start)*100];

% Helper function for clean journal axes properties
set_journal_style = @(ax) set(ax, 'FontSize', 11, 'FontName', 'Helvetica', ...
    'Box', 'on', 'TickDir', 'out', 'LineWidth', 1.2, ...
    'XMinorTick', 'on', 'YMinorTick', 'on');

% ==================== Category 1: Hydrodynamic Fields (Unified: Parula) ====================

% Fig 1: Static Pressure Contour
figure('Name', '1. Static Pressure', 'Position', [100, 100, 650, 450], 'Color', 'w');
contourf(X_cm, Z_cm, p, 200, 'LineColor', 'none'); shading interp; hold on;
rectangle('Position', cat_box, 'FaceColor', [0.15 0.15 0.15], 'EdgeColor', 'k', 'LineWidth', 1.5);
colormap(gca, 'parula'); 
cb = colorbar; cb.Label.String = 'Static Pressure (Pa)'; cb.Label.FontSize = 11;
title('1. Steady-State Static Pressure Distribution around Catalyst', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Horizontal Position, X (cm)'); ylabel('Vertical Position, Z (cm)');
set_journal_style(gca);

% Fig 2: Fluid Velocity Magnitude & Streamlines
figure('Name', '2. Velocity and Streamlines', 'Position', [150, 120, 650, 450], 'Color', 'w');
contourf(X_cm, Z_cm, V_fluid, 200, 'LineColor', 'none'); shading interp; hold on;
startx = zeros(1, 18); starty = linspace(0.1, 15.9, 18);
sl = streamline(X_cm, Z_cm, u, v, startx, starty);
set(sl, 'Color', [0.1 0.1 0.1], 'LineWidth', 0.8, 'LineStyle', '-'); 
rectangle('Position', cat_box, 'FaceColor', [0.3 0.3 0.3], 'EdgeColor', 'k', 'LineWidth', 1.5);
colormap(gca, 'parula'); 
cb = colorbar; cb.Label.String = 'Velocity Magnitude (m/s)'; cb.Label.FontSize = 11;
title('2. Fluid Phase Velocity Vector and Modified Streamlines', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Horizontal Position, X (cm)'); ylabel('Vertical Position, Z (cm)');
xlim([0 Lx*100]); ylim([0 Hz*100]);
set_journal_style(gca);

% Fig 3: Global Domain Velocity Contour
figure('Name', '3. Global Velocity Field', 'Position', [200, 140, 650, 450], 'Color', 'w');
contourf(X_cm, Z_cm, V_mag, 200, 'LineColor', 'none'); shading interp; hold on;
rectangle('Position', cat_box, 'EdgeColor', 'w', 'LineWidth', 1.5, 'LineStyle', '--');
colormap(gca, 'parula'); 
cb = colorbar; cb.Label.String = 'Velocity (m/s)'; cb.Label.FontSize = 11;
title('3. Global Velocity Field (No-Slip Condition Effect in Solid Phase)', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Horizontal Position, X (cm)'); ylabel('Vertical Position, Z (cm)');
set_journal_style(gca);

% ==================== Category 2: Thermal Fields (Unified: Hot) ====================

% Fig 4: Global Temperature Contour
figure('Name', '4. Global Temperature Field', 'Position', [250, 160, 650, 450], 'Color', 'w');
contourf(X_cm, Z_cm, T, 200, 'LineColor', 'none'); shading interp; hold on;
rectangle('Position', cat_box, 'EdgeColor', 'w', 'LineWidth', 1.5);
colormap(gca, 'hot'); 
cb = colorbar; cb.Label.String = 'Temperature (^{\circ}C)'; cb.Label.FontSize = 11;
title('4. Global Temperature Field and Thermal Wake Development', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Horizontal Position, X (cm)'); ylabel('Vertical Position, Z (cm)');
set_journal_style(gca);

% Fig 5: Zoomed Catalyst Internal Temperature Contour
figure('Name', '5. Catalyst Internal Temperature', 'Position', [300, 180, 550, 450], 'Color', 'w');
contourf(X_cm, Z_cm, T_solid, 100, 'LineColor', 'none'); shading interp; hold on;
rectangle('Position', cat_box, 'EdgeColor', 'w', 'LineWidth', 2);
colormap(gca, 'hot'); 
cb = colorbar; cb.Label.String = 'Solid Temperature (^{\circ}C)'; cb.Label.FontSize = 11;
xlim([x_cat_start*100-2, x_cat_end*100+2]); ylim([z_cat_start*100-2, z_cat_end*100+2]);
title('5. Internal Temperature Distribution within the Catalyst (Close-up)', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('X (cm)'); ylabel('Z (cm)');
set_journal_style(gca);

% Fig 6: Fluid Phase Temperature Contour
figure('Name', '6. Fluid Phase Temperature', 'Position', [350, 200, 650, 450], 'Color', 'w');
contourf(X_cm, Z_cm, T_fluid, 200, 'LineColor', 'none'); shading interp; hold on;
rectangle('Position', cat_box, 'FaceColor', [0.15 0.15 0.15], 'EdgeColor', 'w');
colormap(gca, 'hot'); 
cb = colorbar; cb.Label.String = 'Fluid Temperature (^{\circ}C)'; cb.Label.FontSize = 11;
title('6. Fluid Phase Temperature Field (Masked Solid Phase)', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Horizontal Position, X (cm)'); ylabel('Vertical Position, Z (cm)');
set_journal_style(gca);

% ==================== Category 3: Quantitative Line Plots ====================

% Fig 7: Horizontal Centerline Temperature Profile
figure('Name', '7. Horizontal Centerline Profile', 'Position', [400, 220, 600, 400], 'Color', 'w');
mid_j = round(Nz/2); 
plot(X_cm(mid_j, :), T(mid_j, :), 'Color', [0.8500, 0.3250, 0.0980], 'LineWidth', 2.5); hold on; % Matplotlib style orange
xline(x_cat_start*100, '--r', 'Catalyst Inlet', 'LabelOrientation', 'aligned', 'FontSize', 9);
xline(x_cat_end*100, '--r', 'Catalyst Outlet', 'LabelOrientation', 'aligned', 'FontSize', 9);
grid on; ax = gca; ax.GridAlpha = 0.15;
title('7. Temperature Profile along the Horizontal Centerline (z = 8 cm)', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Position along flow, X (cm)'); ylabel('Temperature (^{\circ}C)');
set_journal_style(gca);

% Fig 8: Vertical Temperature Profile through Catalyst Core
figure('Name', '8. Vertical Profile', 'Position', [450, 240, 600, 400], 'Color', 'w');
mid_i = round((x_cat_start+x_cat_end)/(2*dx)) + 1; 
plot(T(:, mid_i), Z_cm(:, mid_i), 'Color', [0.6350, 0.0780, 0.1840], 'LineWidth', 2.5); hold on; % Dark red
yline(z_cat_start*100, '--k', 'Catalyst Bottom', 'FontSize', 9);
yline(z_cat_end*100, '--k', 'Catalyst Top', 'FontSize', 9);
grid on; ax = gca; ax.GridAlpha = 0.15;
title('8. Vertical Temperature Distribution through the Catalyst Core (x = 7.5 cm)', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Temperature (^{\circ}C)'); ylabel('Vertical Position, Z (cm)');
set_journal_style(gca);

% ==================== Category 4: Convergence History ====================

% Fig 9: Convergence Residuals Plot
figure('Name', '9. Residual History', 'Position', [500, 260, 600, 420], 'Color', 'w');
iters_range = 1:max_iter;
semilogy(iters_range, res_u_hist(iters_range), 'LineWidth', 1.8); hold on;
semilogy(iters_range, res_v_hist(iters_range), 'LineWidth', 1.8);
semilogy(iters_range, res_p_hist(iters_range), 'LineWidth', 1.8);
semilogy(iters_range, res_T_hist(iters_range), '--', 'LineWidth', 1.8);
grid on; ax = gca; ax.GridAlpha = 0.2;
legend({'Residual U', 'Residual V', 'Residual P', 'Residual T'}, 'Box', 'on', 'EdgeColor', [0.8 0.8 0.8]);
title('9. Convergence History of Residuals for SIMPLER Algorithm', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Iteration Number'); ylabel('Normalized Residuals');
set_journal_style(gca);