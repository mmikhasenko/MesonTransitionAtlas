# Coupling-free amplitudes for the PDG modes in subjobs.tsv, on the solved GI
# wavefunctions (atlas cache, cache/states.jls). No oscillator (SHO) input
# enters and the strong couplings are not fixed here.
#
# Kinematics follow the documented route: amplitudes are evaluated with every
# state at its model mass, then each partial wave is moved to the PDG 2026
# momentum with mass_correction_factor(...; target_momentum, partial_wave), and
# the width is 1000 q / (2π(2J+1)) Σ|M|² at that momentum (partial_width for
# PseudoscalarEmission). check_mass_correction.jl shows this equals evaluating
# with relabelled PDG masses. A channel closed at model masses has no reference
# amplitude and is reported as refused.
#
# For each strong decay the amplitudes are stored at (g, h) = (1, 0) and
# (0, 1); since they are linear in (g, h),
#     Γ(g, h) = Σ_pairs w Σ_waves |g a + h c|²
# with w = 1000 q / (2π(2J+1)) times the product factor. Identical daughters
# need no extra factor: the amplitude carries 1/√2 when both daughters are the
# same state. couplings.py fits (g, h). Radiative and two-photon widths need no
# coupling and are stored directly, at PDG masses.
#
#   julia --project=. pdg/amplitudes.jl        (from the atlas root)
#
# For two pseudoscalar daughters one emission assignment is kept (emitted meson
# lighter in the order π < K < η < η′); a call refused on the full states is
# retried on the S+P states. Writes strong_basis.tsv and widths.tsv.

using GIModel, GIModel.QuarkModelTransitions
using Serialization, Printf, LinearAlgebra

struct Rep
    sector::String
    real::String
    key::String
    full::Union{Nothing,PhysicalState}
    sp::Union{Nothing,PhysicalState}
end

const HERE = @__DIR__
const CACHE = joinpath(HERE, "..", "cache", "states.jls")
params, mq = load_parameters_and_quark_masses(default_parameters_path())
reps = deserialize(CACHE)

const MESH = collect(0.005:0.005:40.0)   # GeV⁻¹, as in the atlas
const PRUNE = 1e-4                       # strong pass only
const RAD_DROP = 1e-8

remesh(ps::PhysicalState, drop, m) = PhysicalState(ps.label, m,
    [(basis = c.basis, coefficient = c.coefficient, wave = sample_wave(c.wave, MESH))
     for c in ps.components if abs(c.coefficient) >= drop]; provenance = ps.provenance)

const CACHE_STATES = Dict{Tuple{String,String,String,Symbol,Float64,Symbol},Union{Nothing,PhysicalState}}()
"State of (sector, realization, key) at mass m (GeV), for :strong or :photon, :full or :sp basis."
function state(sec, real, key, m, purpose::Symbol, basis::Symbol)
    get!(CACHE_STATES, (sec, real, key, purpose, m, basis)) do
        r = reps[(sec, real)][key]
        ps = basis == :full ? r.full : r.sp
        ps === nothing && return nothing
        remesh(ps, purpose == :strong ? PRUNE : RAD_DROP, m)
    end
end

const PI_MASS = Dict("+" => 0.13957039, "-" => 0.13957039, "0" => 0.1349768)
const K_MASS = Dict("+" => 0.493677, "-" => 0.493677, "0" => 0.497611, "0bar" => 0.497611)
"PDG mass with charge-specific values for π and K."
function mass_of(sec, real, key, m)
    sec == "ud" && key == "1^1S_0" && return PI_MASS[real]
    sec == "K" && key == "1^1S_0" && return K_MASS[real]
    return m
end

# emitted pseudoscalars, in the atlas order (rank: π 0, K 1, η 2, η′ 3)
const EMITTED = [("ud", "+", "1^1S_0", 0), ("ud", "-", "1^1S_0", 0), ("ud", "0", "1^1S_0", 0),
    ("K", "+", "1^1S_0", 1), ("K", "0", "1^1S_0", 1), ("K", "-", "1^1S_0", 1), ("K", "0bar", "1^1S_0", 1),
    ("iso", "0", "1^1S_0:q", 2), ("iso", "0", "1^1S_0:s", 3)]
emitted_index(sec, real, key) = something(findfirst(e -> e[1:3] == (sec, real, key), EMITTED), 0)

flavor_pairs(ps) = Set(c.basis.flavors for c in ps.components)
function flavor_allowed(P, S, E)
    for (a, b) in flavor_pairs(P), (x, y) in flavor_pairs(S), (z, w) in flavor_pairs(E)
        (z == a && w == x && y == b) && return true
        (w == b && z == y && x == a) && return true
    end
    return false
end

const UNIT_G = PseudoscalarEmission(1.0, 0.0, mq)
const UNIT_H = PseudoscalarEmission(0.0, 1.0, mq)

const PHOTON = MultipolePhotonEmission(mq)
# GI 1985 photon operator (Table VI prescription: E_n smeared with exponent 0.5),
# used by gi_photon.jl for the decays GI did not tabulate.
const GI_PHOTON = PhotonEmission(mq; electric_exponent = 0.5)
const AA = TwoPhotonAnnihilation(mq, [AnnihilationTerm((:u, :u), 4 / 9), AnnihilationTerm((:d, :d), 1 / 9),
    AnnihilationTerm((:s, :s), 1 / 9), AnnihilationTerm((:c, :c), 4 / 9), AnnihilationTerm((:b, :b), 1 / 9)])

struct Daughter
    sector::String
    key::String
    reals::Vector{String}
    mass::Float64
    factor::Float64
end
emittable(d::Daughter) = any(e -> e[1] == d.sector && e[3] == d.key, EMITTED)

pcm(M, m1, m2) = sqrt(max(0.0, (M^2 - (m1 + m2)^2) * (M^2 - (m1 - m2)^2))) / (2M)
"Model (solved) mass of a level in the chosen basis."
function model_mass(sec, real, key, basis)
    ps = (r = reps[(sec, real)][key]; basis == :full ? r.full : r.sp)
    return ps === nothing ? NaN : ps.mass_GeV      # state() then returns nothing
end
"Partial-wave amplitudes of `op` moved to momentum q with mass_correction_factor."
function moved(ch, op, P, q)
    ref = matrix_element(ch, op, P)
    return ref, Dict(w => (iszero(ref[w]) ? zero(ref[w]) :
        ref[w] * mass_correction_factor(ch, op, P; target_momentum = q, partial_wave = w)) for w in partial_waves(ref))
end

"Rows (pair, weight, L, S, a, c) of the coupling-free amplitude basis."
function strong_basis(psec, preal, pkey, pm, ds, basis)
    P = state(psec, preal, pkey, model_mass(psec, preal, pkey, basis), :strong, basis)
    P === nothing && error("no $basis parent state")
    rows, seen, n, nflav, nclosed = Any[], Set{Tuple}(), 0, 0, 0
    for (Sd, Ed) in ((ds[1], ds[2]), (ds[2], ds[1]))
        emittable(Ed) || continue
        for rs in Sd.reals, re in Ed.reals
            haskey(reps, (Sd.sector, rs)) && haskey(reps[(Sd.sector, rs)], Sd.key) || continue
            pair = ((Sd.sector, rs, Sd.key), (Ed.sector, re, Ed.key))
            pair in seen && continue
            sidx, eidx = emitted_index(pair[1]...), emitted_index(pair[2]...)
            if sidx > 0
                sr, er = EMITTED[sidx][4], EMITTED[eidx][4]
                (er < sr || (er == sr && eidx >= sidx)) || continue
            end
            S = state(Sd.sector, rs, Sd.key, model_mass(Sd.sector, rs, Sd.key, basis), :strong, basis)
            E = state(Ed.sector, re, Ed.key, model_mass(Ed.sector, re, Ed.key, basis), :strong, basis)
            (S === nothing || E === nothing) && continue
            flavor_allowed(P, S, E) || continue
            nflav += 1
            ms, me = mass_of(Sd.sector, rs, Sd.key, Sd.mass), mass_of(Ed.sector, re, Ed.key, Ed.mass)
            pm > ms + me || continue                                  # closed at PDG masses
            if P.mass_GeV <= S.mass_GeV + E.mass_GeV                  # no reference amplitude
                nclosed += 1; continue
            end
            push!(seen, pair); n += 1
            ch, q = TwoMesonChannel(S, E), pcm(pm, ms, me)
            local refg, ag, ah
            try
                refg, ag = moved(ch, UNIT_G, P, q)
                _, ah = moved(ch, UNIT_H, P, q)
            catch e
                occursin("reducing over an empty collection", sprint(showerror, e)) && continue   # exact zero
                rethrow()
            end
            w = 1000 * q / (2π * (2 * refg.initial.J + 1)) * prod(d.factor for d in ds)
            label = join(pair[1], ':') * "+" * join(pair[2], ':')
            for wv in partial_waves(refg)
                push!(rows, (label, w, wv.relative_L, wv.channel_spin, ag[wv], ah[wv]))
            end
        end
    end
    n == 0 && error(nclosed > 0 ? "closed at model masses (no reference amplitude for mass_correction_factor)" :
                    nflav > 0 ? "below threshold at PDG masses" : "forbidden by flavor (OZI or isospin)")
    return rows
end

function photon_width(psec, preal, pkey, pm, d, basis)
    P = state(psec, preal, pkey, pm, :photon, basis)
    total, n = 0.0, 0
    for rs in d.reals
        haskey(reps, (d.sector, rs)) || continue
        S = state(d.sector, rs, d.key, mass_of(d.sector, rs, d.key, d.mass), :photon, basis)
        S === nothing && continue
        # the photon conserves flavor: the daughter must share the parent's quark content
        isempty(intersect(Set(Iterators.flatten(flavor_pairs(P))), Set(Iterators.flatten(flavor_pairs(S))))) && continue
        total += decay_width(matrix_element(S, PHOTON, P)); n += 1
    end
    n == 0 && error("no daughter realization with the parent's flavors")
    return total * d.factor
end

function evaluate(kind, psec, preal, pkey, pm, ds)
    last = nothing
    for basis in (:full, :sp)
        try
            kind == "strong" && return (strong_basis(psec, preal, pkey, pm, ds, basis), "ok $basis")
            kind == "radiative" && return (photon_width(psec, preal, pkey, pm, ds[1], basis), "ok $basis")
            kind == "two-photon" && return (decay_width(TwoPhotonChannel(), AA, state(psec, preal, pkey, pm, :photon, basis)), "ok $basis")
            error("unknown kind $kind")
        catch e
            last = first(split(sprint(showerror, e), '\n'))
        end
    end
    return (NaN, "refused: " * replace(last, '\t' => ' '))
end

BLAS.set_num_threads(1)
if !(@isdefined(LIBRARY_ONLY) && LIBRARY_ONLY)
wout = open(joinpath(HERE, "widths.tsv"), "w")
bout = open(joinpath(HERE, "strong_basis.tsv"), "w")
println(bout, join(("id", "pair", "weight", "L", "S", "re_a", "im_a", "re_c", "im_c"), '\t'))
for line in eachline(joinpath(HERE, "subjobs.tsv"))
    f = split(line, '\t')
    id, kind, psec, preal, pkey, pm, nd = f[1], f[2], f[3], f[4], f[5], parse(Float64, f[6]), parse(Int, f[7])
    ds = [Daughter(f[8+5i], f[9+5i], split(f[10+5i], ','), parse(Float64, f[11+5i]), parse(Float64, f[12+5i])) for i in 0:nd-1]
    if !haskey(reps, (psec, preal)) || !haskey(reps[(psec, preal)], pkey)
        w, st = NaN, "parent level $pkey not in the solved set"
    elseif any(d -> !haskey(reps, (d.sector, first(d.reals))) || !haskey(reps[(d.sector, first(d.reals))], d.key), ds)
        w, st = NaN, "daughter level not in the solved set"
    else
        t = time()
        w, st = evaluate(kind, psec, preal, pkey, pm, ds)
        if w isa Vector
            for (label, wt, L, S, a, c) in w
                println(bout, join((id, label, wt, L, S, real(a), imag(a), real(c), imag(c)), '\t'))
            end
            w = kind == "strong" ? NaN : w
        end
        @printf("%-6s %-10s %-12s %s (%.1f s)\n", id, kind, pkey, st, time() - t); flush(stdout)
    end
    println(wout, join((id, w, st), '\t')); flush(wout)
end
close(wout); close(bout)
end
