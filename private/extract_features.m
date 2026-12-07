function data_feature = extract_features(X, centroids)
% III-D, Eqs. (16)-(19): kernel correlation and mean-centered ReLU.
% X is the padded feature cube; centroids contains vectorized kernels.
% Output: HW-by-K, one response vector per pixel in MATLAB linear order.
[row, col, num_PC] = size(X);
K = size(centroids,2);
w = sqrt(size(centroids,1)/num_PC);
row = row - w+1;
col = col - w+1;

data_feature = zeros(row*col,K);
filter = reshape(centroids,w,w,num_PC,K);
XC = zeros(row*col,K);

for i=1:K
    for j=1:num_PC
        filter0 = filter(:,:,j,i);
        % Eq. (16) is correlation: rotate before MATLAB conv2.
        filter0 = rot90(squeeze(filter0),2);
        
        img = squeeze(X(:, :, j));
        
        convolvedImage = conv2(img,filter0,'valid');
        
        XC(:,i) = XC(:,i) + convolvedImage(:);
    end
end
Z= XC;
% Eqs. (17)-(19): center across K kernels separately for each pixel.
mu = mean(Z, 2);
data_feature = max(bsxfun(@minus, Z, mu), 0);

end
