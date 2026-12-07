function X_extension = MirrowCut(X,hw)
% III-D, after Eq. (14): mirror padding by h_s pixels on each spatial side.
% Input H-by-W-by-D; output (H+2h_s)-by-(W+2h_s)-by-D.
% This legacy implementation requires h_s <= min(H,W).

[row col num_feature] = size(X);

X_extension = zeros(3*row,3*col,num_feature);
for i=1:num_feature
    lr = fliplr(X(:,:,i));
    ud = flipud(X(:,:,i));
    lrud = fliplr(ud);
    
    X_extension(:,:,i) = [lrud ud lrud; lr X(:,:,i) lr; lrud ud lrud];
end
X_extension = X_extension(row+1-hw:2*row+hw,col+1-hw:2*col+hw,:);
end
