(* P31 wave1+2 -- independent symbolic re-derivation, 2026-09-17 *)
Print["--- 1.28 setwise-dominance is NOT necessary ---"];
VA = 1 + l + s; VB = Min[2 s, 2 l];
Print["  V_B <= V_A on the orthant: ",
  Resolve[ForAll[{l,s}, l>=0 && s>=0, VB <= VA], Reals]];
Print["  NEGATIVE CONTROL (raise B's slopes to 3, mixture no longer undercuts): ",
  Resolve[ForAll[{l,s}, l>=0 && s>=0, Min[3 s, 3 l] <= VA], Reals]];
Print["  witness that the control fails: lambda=sigma=2 -> LHS ", Min[6,6], " RHS ", 1+2+2];

Print["--- 1.28 mixture condition <=> V_B <= C^A_g, checked symbolically ---"];
(* A grain (H,N,A); B grains b1,b2. Mixture condition with weight p. *)
b1 = {0,0,2}; b2 = {0,2,0}; ag = {1,1,1};
mix[p_] := p b1 + (1-p) b2;
Print["  mixture at p=1/2: ", mix[1/2], "  dominates A's grain componentwise: ",
  And @@ Thread[mix[1/2] <= ag]];
Print["  no single grain of B dominates A's grain: ",
  Not[Or[And @@ Thread[b1 <= ag], And @@ Thread[b2 <= ag]]]];

Print["--- 2.10 the zero-assembly reserve is a singular limit ---"];
Print["  R_w(a) = (tau-Bw)/a, limit as a -> 0+: ",
  Limit[(tau - Bw)/a, a -> 0, Direction -> "FromAbove", Assumptions -> tau > Bw]];
Print["  NEGATIVE CONTROL, tau < Bw (word grain already unaffordable): ",
  Limit[(tau - Bw)/a, a -> 0, Direction -> "FromAbove", Assumptions -> tau < Bw]];

Print["--- 1.27 the admissible wedge, exactly ---"];
Hjw = 132666553447543183/10^18 ; Njw = 5855; Hew = 0; New = 40000;
lamhi[t_] := (t - 133/1000)/Njw;
lamlo[t_] := (t - Hew)/New;
Print["  lambda_hi(2.0) = ", N[(2 - 0.13266553447543183)/5855, 10]];
Print["  lambda_lo(2.0) = ", N[2/40000, 10]];
Print["  lambda_hi(1.5) = ", N[(1.5 - 0.13266553447543183)/5855, 10]];
Print["  wedge nonempty at tau: ", Reduce[(t - 0.13266553447543183)/5855 > t/40000 && t > 0, t]];
(* P31 -- independent re-derivation of the P2-under-acquisition counterexample.
   Coded straight from the equations in model/cost.py's docstrings, NOT by
   calling the Python. *)
Lw = 10.8965; kap = 2.523107*10^-4; lam = 1.292503*10^-5;
gr = {{"g0", 0.432857, 50388, 1.226228}, {"g1", 1.976192, 13872, 4.159867},
      {"g2", 1.357041, 5051, 7.572506}, {"g3", 0.696306, 42474, 10.252833}};
sizeMin = Min[gr[[All,4]]];
k[N_, s_] := Exp[-kap s N];
neff[g_, s_] := k[g[[3]], s] (Lw/g[[4]]) + (1 - k[g[[3]], s]) (Lw/sizeMin);
C1[g_, s_] := g[[2]] + lam g[[3]] + s Max[0, neff[g, s] - 1];
pick[s_] := First[SortBy[gr, {C1[#, s] &, -#[[4]] &}]];
Print["sigma  chosen  size     cost"];
Do[Print[NumberForm[s,{6,4}], "  ", pick[s][[1]], "  ",
   NumberForm[pick[s][[4]],{8,4}], "  ", NumberForm[C1[pick[s],s],{8,6}]],
  {s, {0.03, 0.06, 0.09, 0.12}}];
Print["P2 violated (chosen size falls as sigma rises): ",
  pick[0.09][[4]] < pick[0.06][[4]]];
Print["NEGATIVE CONTROL -- same orthography on the PLAIN cost, where P2 is a theorem:"];
A2[g_] := Max[0, Lw/g[[4]] - 1];
C0[g_, s_] := g[[2]] + lam g[[3]] + s A2[g];
pick0[s_] := First[SortBy[gr, {C0[#, s] &, -#[[4]] &}]];
Print["  sizes chosen at sigma = 0.03,0.06,0.09,0.12: ",
  Table[pick0[s][[4]], {s, {0.03,0.06,0.09,0.12}}]];
Print["  plain-cost P2 violated: ",
  Or @@ Table[pick0[sl[[2]]][[4]] < pick0[sl[[1]]][[4]],
    {sl, {{0.03,0.06},{0.06,0.09},{0.09,0.12}}}]];
