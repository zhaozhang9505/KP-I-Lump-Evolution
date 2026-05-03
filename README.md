# KP-I Lump Chain Dynamics

This repository contains MATLAB codes for the numerical study of lump evolution in the KP-I equation under doubly periodic boundary conditions.

We consider the KP-I equation

\[
(u_t+6uu_x+u_{xxx})_x-3u_{yy}=0,
\]

and use a Fourier pseudo-spectral method in space together with an integrating-factor fourth-order Runge--Kutta method in time.

## Main Purpose

The codes study whether a rational lump initial condition remains an isolated lump in a doubly periodic computation, or evolves toward a one-peak lump chain. The diagnostics include peak trajectory, peak amplitude, mass and momentum conservation, and collision tests with a lower-amplitude line soliton.

## Files

- `Sec_2_v_6.m`  
  Direct evolution of a rational lump initial condition with \(V_L=6\).

- `Sec_2_v_45.m`  
  Direct evolution of a rational lump initial condition with \(V_L=4.5\).

- `sec3_1.m`  
  Collision experiment between the evolved block and a line soliton for \(V_L=6\).

- `sec3_2.m`  
  Collision experiment between the evolved block and a line soliton for \(V_L=10\).

## Numerical Method

The spatial derivatives are computed by Fourier spectral differentiation. The nonlinear term is evaluated in physical space, and a standard de-aliasing procedure is used. The time evolution is performed by an integrating-factor RK4 scheme.

## Main Observation

Under doubly periodic boundary conditions, the rational lump initial condition evolves toward a coherent structure whose velocity, amplitude and collision behavior are closer to those of a one-peak lump chain than to those of an isolated lump on the infinite plane.

In particular, when the evolved block collides with a lower-amplitude line soliton, the line soliton develops a measurable phase shift. This behavior is consistent with lump-chain--line interaction and not with isolated lump--line asymptotics.

## Requirements

The codes were written and tested in MATLAB. No external toolbox is required beyond standard MATLAB numerical and plotting functions.

## Author

Zhao Zhang  
School of Mathematics and Statistics, Lingnan Normal University
