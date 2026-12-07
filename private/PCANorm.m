function XPCANorm = PCANorm(X, num_component)
% III-B: PCA reduction before deeper layers; III-D, Eq. (22): spectral fusion.
% Input N-by-C; output N-by-D. Center channels, then project onto the
% leading covariance singular vectors. No variance normalization is applied.


X_norm = bsxfun(@minus,X,mean(X));

Sigma = X_norm'*X_norm/size(X_norm,1);

[U S V] = svd(Sigma);

XPCANorm = X_norm * U(:,1:num_component);


end
