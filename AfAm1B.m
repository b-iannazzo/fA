function [F, out] = AfAm1B(funzione, A, B, opts)
% F = AfAm1B(funzione, A, B, alg = 'choleskysvd')
%
% funzione function defined in the spectrum of A^{-1}B
% A, B     positive definite matrices
% F        Af(A^{-1}B)
% opts.alg algorithm
%      'choleskyschur' : uses the Cholesky-Schur algorithm
%      'choleksysvd'   : uses the SVD of R_BR_A^{-1}
%      'choleskysvd2'  : uses the SVD of R_BR_A^{-1}, variant
%      'gsvd'          : uses the GSVD of R_A, R_B
%      'gepcs'         : uses eig(A,B) with Cholesky-Schur algorithm
%      'vpa'           : uses Cholesky-Schur algorithm in vpa
% opts.swap swap A and B if necessary
%      0 : no swap
%      1 : swap if necessary
%
% code by Bruno Iannazzo 2026
%
% Reference
%
% D. A. Bini and B. Iannazzo, Algorithms for functions of positive 
% definite matrices and definite pencils, arXiv preprint 2026

arguments
    funzione
    A
    B
    opts.alg = 'choleskysvd'
    opts.swap = 1
    opts.digits = 40
end
alg = opts.alg;

f = funzione;
f2 = @(x)(f(x.^2)./x); % f2(x) = f(x^2)/x
g = @(x)(x.*f(1./x)); % g(x) = xf(1/x)
g2 = @(x)(g(x.^2)./x); % g2(x) = g(x^2)/x

if opts.swap
    RA = chol(A);
    RB = chol(B);
    if cond(RA) > cond(RB)
        f = g;
        f2 = g2;
        M = RA;
        RA = RB;
        RB = M;
    end
end

switch alg
    case {'choleskyschur', 1}
        if opts.swap % if opts.swap = 1 RA and RB have been computed
        else % we compute RA and RB
            RA = chol(A);
            RB = chol(B);
        end
        P = RB / RA; 
        [U, D] = schur(P' * P); % compute the Schur decomposition of
                                % RA^{-*}BRA^{-1}
        fd = f(diag(D)); 
        P = RA' * U;
        F = P * diag(fd) * P'; % compute F
        F = (F + F')/2; % forces symmetry

    case {'choleskysvd', 2}
        if opts.swap % if opts.swap = 1 RA and RB have been computed
        else % we compute RA and RB
            RA = chol(A);
            RB = chol(B);
        end
        [U, sigma, V] = svd(RB / RA, 'vector'); % compute the SVD of 
                                                % RB*RA^{-1}
        fd = f2(sigma);
        F = RB' * U * diag(fd) * V' * RA; % compute F
        F = (F + F')/2; % force symmetry

    case {'choleskysvd2', 3}
        if opts.swap % if opts.swap = 1 RA and RB have been computed
        else % we compute RA and RB
            RA = chol(A);
            RB = chol(B);
        end
        [U, sigma, V] = svd(RB / RA, 'vector'); % compute the SVD of 
                                                % RB*RA^{-1}
        fd = f(sigma.^2);
        P = RA' * V;
        F = P * diag(fd) * P'; % compute F
        F = (F + F')/2; % force symmetry

    case {'gsvd', 4}
        if opts.swap % if opts.swap = 1 RA and RB have been computed
        else % we compute RA and RB
            RA = chol(A);
            RB = chol(B);
        end
        [PA, PB, R, ZA, ZB] = gsvd(RA, RB); % compute the GSVD of (RA, RB)
        sigmaA = diag(ZA).^2;
        sigmaB = diag(ZB).^2; 
        fd = sigmaA.*f(sigmaB./sigmaA); 
        F = R * diag(fd) * R'; % compute F
        F = (F + F')/2; % force symmetry

    case {'gepcs', 5} 
        if opts.swap
            f = g;
        end
        [U, D] = eig(B, A); % apply che Cholesky-Schur algorithm to the
                            % pencil B-\lambda A
        U = U' * A;
        F = U' * diag(f(diag(D))) * U; % compute F
        F = (F + F')/2; % force symmetry

    case {'vpa', 0}
        A2 = vpa(A);
        B2 = vpa(B);
        RA = chol(A2);
        RB = chol(B2);
        P = RB / RA;
        [U, d] = eig(P' * P);
        P = RA' * U;
        F = P * diag(f(diag(d))) * P';
        F = (F + F')/2;

end

end
