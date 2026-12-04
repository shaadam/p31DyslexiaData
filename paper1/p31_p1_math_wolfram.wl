z = InverseCDF[NormalDistribution[], 5/100];
c[r_] := CDF[BinormalDistribution[r], {z, z}];
Print["C(.05,.05;0.9)=", N[c[9/10], 12]];
Print["control: C at rho=0 equals C at 0.9? ", Abs[N[c[0], 12] - N[c[9/10], 12]] < 10^-6];
(* expected switches between two independent uniform r-subsets of t: r - E|overlap| = r - r^2/t *)
e = Simplify[r - r^2/t];
Print["r(t-r)/t identity: ", Simplify[e == r (t - r)/t]];
(* Controls print Booleans on a non-degenerate domain, not symbolic equations. *)
Print["control r(t-r)/(t+1) disagrees at every 0<r<t<=13: ", AllTrue[Flatten[Table[(e /. {r -> rr, t -> tt}) != rr (tt - rr)/(tt + 1), {tt, 2, 13}, {rr, 1, tt - 1}]], TrueQ]];
Print["betabin var: ", Simplify[Variance[BetaBinomialDistribution[k, m + 1 - k, n]]/n^2 == k (m + 1 - k) (m + n + 1)/(n (m + 1)^2 (m + 2))]];
vb[kk_, mm_, nn_] := Variance[BetaBinomialDistribution[kk, mm + 1 - kk, nn]]/nn^2;
Print["control betabin var binomial-only disagrees at every 1<=k<=m<=8, 2<=n<=8: ", AllTrue[Flatten[Table[vb[kk, mm, nn] != kk (mm + 1 - kk)/(nn (mm + 1)^2), {mm, 1, 8}, {kk, 1, mm}, {nn, 2, 8}]], TrueQ]];
Print["degeneracy note, same control at n = 1 coincides everywhere: ", AllTrue[Flatten[Table[vb[kk, mm, 1] == kk (mm + 1 - kk)/((mm + 1)^2), {mm, 1, 8}, {kk, 1, mm}]], TrueQ]];
