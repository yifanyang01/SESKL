function X_mnf = MNF_transform(Data,num_PC)
% III-A (after Eq. (2)): retain D components ordered by generalized
% signal/noise eigenvalues. Input H_smooth: H-by-W-by-B; output: HW-by-D.
% Implementation: noise covariance uses adjacent flattened pixel differences.

[row,col,bands] = size(Data);

X = reshape(Data,row*col,bands);

noise = diff(X);

noise_cov = cov(noise);

signal_cov = cov(X);

[V,D] = eig(signal_cov,noise_cov);

[~,idx] = sort(diag(D),'descend');

V = V(:,idx);

X_mnf = X * V(:,1:num_PC);

end
