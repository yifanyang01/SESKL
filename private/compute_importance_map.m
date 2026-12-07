function importance = compute_importance_map(X,alpha,beta,gamma)
% III-B, Eqs. (3)-(8): sampling importance on whitened feature channels Z.
% These channels are transformed components, not original wavelength bands.
% Each nonnegative cue is maximum-normalized; eps handles constant inputs.

[row,col,b]=size(X);

%% Eq. (3): adjacent-channel variation I_ch

spec_grad=zeros(row,col);

for i=1:b-1
    spec_grad=spec_grad+abs(X(:,:,i+1)-X(:,:,i));
end

spec_grad=spec_grad/max(max(spec_grad(:)),eps);

%% Eqs. (4)-(5): channel mean and spatial gradient I_spat

mean_img=mean(X,3);

[Gx,Gy]=gradient(mean_img);

spatial_grad=sqrt(Gx.^2+Gy.^2);

spatial_grad=spatial_grad/max(max(spatial_grad(:)),eps);

%% Eq. (6): local STANDARD DEVIATION I_var (not variance)

local_var=stdfilt(mean_img,ones(5));

local_var=local_var/max(max(local_var(:)),eps);

%% Eqs. (7)-(8): weighted fusion and probability normalization

importance=alpha*spec_grad+beta*spatial_grad+gamma*local_var;

% Numerical safeguard: positive mass even for a constant feature cube.
importance=importance+1e-6;

importance=importance/sum(importance(:));

end