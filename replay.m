% Regenerate Tables A2 and A3 of Zhu et al. (2017), Int J Environ Res Public Health 14(10):1155.
% One program: MATLAB's default generator (seed 5489), 547 uniform draws, in this order.
% Runs in MATLAB (rng('default')) and in GNU Octave (state loaded from mt19937_seed5489_state.txt).
if exist('OCTAVE_VERSION', 'builtin')
  rand('state', load('mt19937_seed5489_state.txt'));
else
  rng('default');
end
u = rand(547, 1);
infraction = floor(45 + 96 * u(433:455));      % Table A3, Infraction Number (draws 433-455 = 0-based 432-454)
reward     = floor(800 + 101 * u(502:524));    % Table A2, Reward for Attacker
penalty    = floor(-400 + 51 * u(525:547));    % Table A2, Penalty for Defender

pub_penalty    = [-368, -361, -353, -351, -391, -393, -365, -396, -374, -373, -357, -376, -380, -366, -363, -374, -383, -393, -371, -387, -398, -362, -388]';
pub_reward     = [854, 887, 826, 832, 812, 894, 865, 848, 864, 855, 865, 854, 872, 852, 900, 822, 810, 811, 806, 840, 845, 836, 877]';
pub_infraction = [106, 136, 68, 109, 72, 109, 111, 51, 69, 66, 109, 126, 78, 119, 109, 45, 102, 82, 132, 45, 89, 85, 89]';

k1 = nnz(penalty == pub_penalty);
k2 = nnz(reward == pub_reward);
k3 = nnz(infraction == pub_infraction);
fprintf('Penalty for Defender: %d of 23 cells reproduced\n', k1);
fprintf('Reward for Attacker: %d of 23 cells reproduced\n', k2);
fprintf('Infraction Number: %d of 23 cells reproduced\n', k3);
fprintf('%d of 69 cells reproduced in MATLAB/Octave.\n', k1 + k2 + k3);
