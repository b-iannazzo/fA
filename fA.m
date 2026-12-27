function [F, out] = fA(funzione, A, opts)
% F = ALGORITHMS(funzione, A, alg = 'choleskysvd')
%
% funzione function defined in the spectrum of A
% A        positive definite matrix
% opts.alg algorithm
%          'schur'        : uses the Schur decomposition of A
%          'eig'          : uses the eigendecomposition of A
%          'choleskysvd'  : uses the SVD of chol(A)
%          'choleksysdv2' : uses the SVD of chol(A), variant
% F f(A)
%
% Code by Bruno Iannazzo 2026
%
% Reference
%
% D. A. Bini and B. Iannazzo, Algorithms for functions of positive 
% definite matrices and definite pencils, arXiv preprint 2026

arguments
    funzione
    A
    opts.alg = 'choleskysvd'
    opts.digits = 40 % digits of the VPA algorithm
end
alg = opts.alg;

f = funzione;
f2 = @(x)(f(x.^2)./x); % f2 = f(x^2)/x

switch alg
    case {'schur', 1}
        % A = U * D * U' (Schur decomposition)
        % f(A) = f(U * D * U') = U * f(D) * U'
        [U, D] = schur(A); % form the Schur form of A
        fd = f(diag(D)); % compute the diagonal of f(A)
        F = U * diag(fd) * U'; % compute f(A)
        F = (F + F')/2; % force symmetry
        if nargout>1
            out.U = U; 
            out.D = D;
        end

    case {'eig', 2}
        [U, d] = eig(A, 'vector'); % form the eigendecomposition of A
        fd = f(d); % compute the diagonal of f(A)
        F = U * diag(fd) * U'; % compute f(A)
        F = (F + F')/2; % force symmetry
        if nargout>1
            out.U = U; 
            out.d = d;
        end

    case {'choleskysvd', 3}
        % R = U * Z * V', Z = diag(sigma) (SVD decomposition)
        % f(A) = f(R'*R) = f(V * Z * U' * U * Z * V')
        %      = V * f(Z^2) * V' = R' * inv(Z) * U' * U  * f(Z^2) * V'
        %      = R' * inv(Z) * f(Z^2) * V' = R' * f2(Z) * V'
        %      f2(x) = f(x^2)/x;
        R = chol(A); % compute the Cholesky factor of A
        [U, sigma, V] = svd(R, 'vector'); % compute the SVD of R
        fd = f2(sigma); 
        F = R' * U * diag(fd) * V'; % compute F
        F = (F + F')/2; % force symmetry
        if nargout > 1
            out.R = R; 
            out.U = U; 
            out.sigma = sigma; 
            out.V = V;
        end

    case {'choleskysvd2', 4}
        % R = U * Z * V', Z = diag(sigma) (SVD decomposition)
        % f(A) = f(R'*R) = f(V * Z * U' * U * Z * V')
        %      = V * f(Z^2) * V'
        R = chol(A); % compute the Cholesky factor of A
        [U, sigma, V] = svd(R, 'vector'); % compute the SVD of R
        fd = f(sigma.^2); % compute the diagonal of F
        F = V * diag(fd) * V'; % compute F
        F = (F + F')/2; % force symmetry
        if nargout > 1
            out.R = R; 
            out.U = U;
            out.sigma = sigma; 
            out.V = V;
        end
        
    case {'matlab', 0}
        % requires a primary matrix function
        F = f(A);

    case {'vpa', 10}
        A = vpa(A, digits); 
        [U, D] = eig(A); % compute the eigendecomposition
        fd = f(diag(D)); % compute the diagonal of F
        F = U * diag(fd) * U'; % compute F
        F = (F + F')/2; % force symmetry

end
