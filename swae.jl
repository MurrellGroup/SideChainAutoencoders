using Pkg
Pkg.activate(".")
Pkg.add(["Flux", "Distributions", "Dates", "BatchedTransformations", "Onion", "DLProteinFormats", "LearningSchedules", "CannotWaitForTheseOptimisers", "JLD2"])
Pkg.add(["CUDA", "cuDNN"])
using Flux, Distributions, Dates, BatchedTransformations, Onion, StatsBase, ProteinChains, Distributions, Random
using DLProteinFormats: load, CHAIN_FEATS_64, PDBSimpleFlatV2, PDBAtom14, PDBClusters, PDBTable, sample_batched_inds, length2batch, featurizer, CHAIN_FEATS_V1, broadcast_features, pdbid_clean
import DLProteinFormats
using LearningSchedules
using CannotWaitForTheseOptimisers: Muon
using JLD2: jldsave
import JLD2

using Statistics, LinearAlgebra

local_atom14(locs, rots, atom14) = Inverse(Translation(locs) ∘ Rotation(rots))(atom14)
global_atom14(locs, rots, atom14) = (Translation(locs) ∘ Rotation(rots))(atom14)

function atom14_to_aacodes(atom14_coords::AbstractArray{<:Real,3}; radius::Real=0.02) #Tolerance assuming nm
    r2 = radius^2
    L = size(atom14_coords, 3)
    seq = Vector{Char}(undef, L)

    @inbounds for i in 1:L
        n1, n2, n3 = atom14_coords[1,1,i], atom14_coords[2,1,i], atom14_coords[3,1,i]
        a1, a2, a3 = atom14_coords[1,2,i], atom14_coords[2,2,i], atom14_coords[3,2,i] # CA
        c1, c2, c3 = atom14_coords[1,3,i], atom14_coords[2,3,i], atom14_coords[3,3,i] # C
        o1, o2, o3 = atom14_coords[1,4,i], atom14_coords[2,4,i], atom14_coords[3,4,i] # O

        counts = Int[0, 0, 0, 0]  # N, CA, C, O (virtual placements among atoms 5:14)

        for j in 5:14
            x, y, z = atom14_coords[1,j,i], atom14_coords[2,j,i], atom14_coords[3,j,i]

            d2n  = (x-n1)^2 + (y-n2)^2 + (z-n3)^2
            d2ca = (x-a1)^2 + (y-a2)^2 + (z-a3)^2
            d2c  = (x-c1)^2 + (y-c2)^2 + (z-c3)^2
            d2o  = (x-o1)^2 + (y-o2)^2 + (z-o3)^2

            bestk, bestd2 = 1, d2n
            if d2ca < bestd2; bestk, bestd2 = 2, d2ca; end
            if d2c  < bestd2; bestk, bestd2 = 3, d2c;  end
            if d2o  < bestd2; bestk, bestd2 = 4, d2o;  end

            if bestd2 <= r2
                counts[bestk] += 1
            end
        end

        token = get(DLProteinFormats.placement_count_to_token, (counts[1], counts[2], counts[3], counts[4]), "UNK")
        if token == "UNK" || token == "PAD" || token == "-"
            seq[i] = 'X'
        else
            ol = DLProteinFormats.oneletter_resname(token)
            seq[i] = ol isa Char ? ol : ol[1]
        end
    end

    return String(seq)
end

int_seq_from_at14(at14) = DLProteinFormats.aa_to_ints(atom14_to_aacodes(at14))



"""
    gaussian_nll_mlvar(ŷ, y; agg=mean, regu=0.01f0)

Gaussian negative log-likelihood with a single shared variance σ², estimated by ML:
    σ̂² = mean((ŷ - y).^2)  over *all* elements.

Batch handling (for ndims(y) ≥ 2):
- assumes the **last** dimension is batch (B)
- returns `agg` applied over the batch of **per-sample NLL sums**
  (i.e. sum over all non-batch dims, then aggregate over batch)
"""
function gaussian_nll_mlvar(ŷ::AbstractArray{T}, y::AbstractArray; agg=mean, regu::T = T(0.01)) where {T}
    r = ŷ .- y
    n = length(r)
    n == 0 && throw(ArgumentError("inputs must be non-empty"))

    sse = sum(abs2, r)::T
    σ2  = max(sse / T(n), eps(T)) + regu

    log2πσ2 = log(T(2) * T(pi) * σ2)
    nll_elem = @. T(0.5) * (abs2(r) / σ2 + log2πσ2)

    if ndims(nll_elem) == 1
        return agg(nll_elem)
    else
        nonbatch_dims = ntuple(identity, ndims(nll_elem) - 1)  # (1,2,...,nd-1)
        per_sample = dropdims(sum(nll_elem; dims=nonbatch_dims); dims=nonbatch_dims)  # length B
        return agg(per_sample)
    end
end

# SWAE-style random 1D projections: z is (dz, B) -> returns (B, K)
function sliced_projections(z::AbstractMatrix; K::Int=64)
    dz, _B = size(z)
    W = Flux.Zygote.@ignore similar(z, dz, K)
    Flux.Zygote.@ignore randn!(W)
    Flux.Zygote.@ignore W ./= sqrt.(sum(abs2, W; dims=1) .+ eps(eltype(W)))
    return z' * W
end

"""
    swae_regularizer(μ; quantiles, weights, K=64, λ=1f0, scale=1000f0)

Pure SWAE-style sliced Wasserstein regularizer to N(0,1):

- μ: (dz, B), batch last
- returns a scalar penalty based on sorted projected samples vs standard normal quantiles

`quantiles`/`weights` must be broadcastable to (B, K). If they are length-B (or (B,1)),
they broadcast across K.
"""
function swae_regularizer(μ::AbstractMatrix;
                          quantiles,
                          weights,
                          K::Int = 64,
                          λ::Float32 = 1f0,
                          scale::Float32 = 1000f0)
    s = copy(sliced_projections(μ; K=K))                  # (B, K)
    perm = Flux.Zygote.@ignore sortperm(s, dims=1)
    pen = mean((s[perm] .- quantiles).^2 .* weights) * scale
    return λ * pen
end

# ----------------------------
# Device / data plumbing
# ----------------------------
ENV["CUDA_VISIBLE_DEVICES"] = 0
device!(0)
device = gpu

dat = JLD2.load("pdb-atom14.jld2")["data"]

LATENT_D = 8

# Precomputed 1D N(0,1) targets (for B=2048) and weights (pdf) on GPU
quantiles = gpu(Float32.(quantile.(Ref(Normal()), 1/2049:1/2049:(1-1/2049))))
weights   = gpu(Float32.(pdf.(Ref(Normal()), quantiles)))

function samplebatch(; batchsize=2048)
    locs = zeros(Float32, 3, 1, batchsize)
    rots = zeros(Float32, 3, 3, batchsize)
    atom11 = zeros(Float32, 3, 11, batchsize)
    current = 1
    while current <= batchsize
        d = rand(dat)
        l = length(d.AAs)
        max_per_sample = 100
        inds = sample(1:l, min(max_per_sample, l), replace=false)
        for i in inds
            locs[:, :, current] = d.locs[:, :, i]
            rots[:, :, current] = d.rots[:, :, i]
            atom11[:, :, current] = d.atom14_coords[:, 4:end, i]
            current += 1
            current > batchsize && break
        end
        current > batchsize && break
    end
    b = reshape(local_atom14(locs, rots, atom11), 33, :)
    any(isnan.(b)) && return samplebatch(; batchsize=batchsize)
    return b
end

# ----------------------------
# Deterministic SWAE-style AE
# ----------------------------
# Encoder now outputs ONLY μ (no logvar, no KL).\
model_d = 256
encoder = Chain(
    Dense(33 => model_d, swish),
    LayerNorm(model_d),
    StarGLU(model_d, 2*model_d),
    LayerNorm(model_d),
    Dense(model_d => LATENT_D),
)

decoder = Chain(
    Dense(LATENT_D => model_d, swish),
    LayerNorm(model_d),
    StarGLU(model_d, 2*model_d),
    LayerNorm(model_d),
    Dense(model_d => 33),
)

model = (; encoder, decoder) |> device

function encode_mean(m, x::AbstractMatrix)
    size(x, 1) == 33 || error("Expected x shape (33, batch). Got size(x)=$(size(x)).")
    return m.encoder(x)  # (LATENT_D, B)
end

decode_latent(m, z::AbstractMatrix) = m.decoder(z)

# Add small robustness noise to μ for reconstruction ONLY (not a VAE reparam, no KL).
function encode_latent(m, x::AbstractMatrix, ϵ; noise_scale::Float32 = 0.02f0)
    μ = encode_mean(m, x)
    size(ϵ) == size(μ) || error("Expected ϵ size $(size(μ)); got $(size(ϵ)).")
    z = μ .+ (noise_scale .* ϵ)
    return z, μ
end

"""
    ae_loss(m, x, ϵ; noise_scale=0.02, λreg=1, ...)

Pure deterministic AE + SWAE-ish latent matching. No KL anywhere.
- recon: Gaussian NLL with ML σ² (+regu) on x̂ vs x
- latent regularizers: applied to μ (deterministic codes)
- noise: only used to perturb μ before decoding for robustness
"""
function ae_loss(m, x::AbstractMatrix, ϵ;
                 noise_scale::Float32 = 0.02f0,
                 λreg::Float32 = 1f0)
    z, μ = encode_latent(m, x, ϵ; noise_scale=noise_scale)
    x̂ = decode_latent(m, z)

    recon = gaussian_nll_mlvar(x̂, x; regu=eltype(x̂)(0.01))
    #recon = Flux.Losses.mse(x̂, x)

    reg = swae_regularizer(z;
        quantiles=quantiles, weights=weights,
    )

    if rand() < 0.01
        @show recon, reg
    end

    return recon + λreg * reg
end

# ----------------------------
# Training loop (kept structure/logging; β/KL removed)
# ----------------------------
sched = burnin_learning_schedule(0.00001f0, 0.010f0, 1.05f0, 0.9999f0)
opt_state = Flux.setup(Muon(eta=sched.lr), model)

#For monitoring:
rec = dat[100]
local_atoms = reshape(local_atom14(rec.locs, rec.rots, rec.atom14_coords[:,4:end,:]), 33, :) |> device
d = Dict(zip(0:25,'A':'Z'))
chain_letters = get.((d,), rec.chainids, 'Z')
global_ncac = Frames(rec.rots, reshape(rec.locs,3,:) .* 10)(ProteinChains.STANDARD_RESIDUE); #Angstroms?

for epoch in 1:3
    if epoch == 3
        sched = linear_decay_schedule(sched.lr, 0.000000001f0, 1000)
    end
    for i in 1:10000
        x = device(samplebatch())
        ϵ = CUDA.randn(Float32, LATENT_D, size(x, 2))
        random_z = CUDA.randn(Float32, LATENT_D, 1024) #For inverse consistency loss
        l, grad = Flux.withgradient(model) do m
            ae_loss(m, x, ϵ; noise_scale=0.1f0, λreg=1f0) + Flux.Losses.mse(random_z, encode_mean(model, decode_latent(model, random_z)))
        end
        Flux.update!(opt_state, model, grad[1])

        if mod(i, 10) == 0
            Flux.adjust!(opt_state, next_rate(sched))
            println("$epoch,$i, lr:$(sched.lr), l:$(l)")
        end

        if i % 500 == 0
            b = samplebatch(; batchsize=128) |> device
            μ = encode_mean(model, b)
            x̂ = decode_latent(model, μ)  # decode without noise for clean recon check
            @show std(μ), Flux.Losses.mse(x̂, b)

            random_z = CUDA.randn(Float32, LATENT_D, 1024) #For inverse consistency loss
            con_loss = Flux.Losses.mse(random_z, encode_mean(model, decode_latent(model, random_z)))
            @show con_loss
        
            # From noise (prior sampling):
            z = CUDA.randn(Float32, LATENT_D, size(local_atoms, 2))
            x̂ = decode_latent(model, z)
            x̂3d = reshape(x̂, 3, 11, :)
            global_atom11 = global_atom14(rec.locs, rec.rots, cpu(x̂3d))
            at14 = cat(global_ncac ./ 10, global_atom11, dims=2) # nm
            println(atom14_to_aacodes(at14))

            # From structure (encode -> decode). Add small robustness noise.
            ϵs = CUDA.randn(Float32, LATENT_D, size(local_atoms, 2))
            z, μs = encode_latent(model, local_atoms, ϵs; noise_scale=0.02f0)
            x̂ = decode_latent(model, z)
            x̂3d = reshape(x̂, 3, 11, :)
            global_atom11 = global_atom14(rec.locs, rec.rots, cpu(x̂3d))
            at14 = cat(global_ncac ./ 10, global_atom11, dims=2) # nm
            println(atom14_to_aacodes(at14))

            # Latent marginals panel (μ)
            b = samplebatch() |> device
            μp = encode_mean(model, b) |> cpu
            plotarr = [histogram(μp[j, :], bins=-3:0.1:3, label=:none, alpha=0.3) for j in 1:LATENT_D]
            pl = plot(plotarr..., layout=(4,2), legend=false, size=(2000,2000))
            savefig("pdbs/latent_distributions_panel.pdf")
        end
    end
end

jldsave("sidechain_SWAE_dim$(LATENT_D)_model$(model_d)_ns0.1.jld", model_state = cpu(model));

rec = dat[100]
d = Dict(zip(0:25,'A':'Z'))
chain_letters = get.((d,), rec.chainids, 'Z')
global_ncac = Frames(rec.rots, reshape(rec.locs,3,:) .* 10)(ProteinChains.STANDARD_RESIDUE); #Angstroms

struc_original = DLProteinFormats.unflatten(DLProteinFormats.Atom14(), rec.AAs, chain_letters, rec.resinds, rec.atom14_coords)
ProteinChains.writepdb("pdbs/original.pdb", struc_original)

local_atoms = reshape(local_atom14(rec.locs, rec.rots, rec.atom14_coords[:,4:end,:]), 33, :) |> device
local_z = encode_mean(model, local_atoms)
local_x̂ = decode_latent(model, local_z)
local_x̂3d = reshape(local_x̂, 3, 11, :)
global_atom11 = global_atom14(rec.locs, rec.rots, cpu(local_x̂3d))
at14 = cat(global_ncac ./ 10, global_atom11, dims = 2) #nm
struc = DLProteinFormats.unflatten(DLProteinFormats.Atom14(), rec.AAs, chain_letters, rec.resinds, at14)
ProteinChains.writepdb("pdbs/recon_nonoise.pdb", struc)

for i in 1:5
    ϵs = CUDA.randn(Float32, LATENT_D, size(local_atoms, 2))
    z, μs = encode_latent(model, local_atoms, ϵs; noise_scale=0.1f0)
    x̂ = decode_latent(model, z)
    x̂3d = reshape(x̂, 3, 11, :)
    global_atom11 = global_atom14(rec.locs, rec.rots, cpu(x̂3d))
    at14 = cat(global_ncac ./ 10, global_atom11, dims = 2) #nm
    println(atom14_to_aacodes(at14))
    struc = DLProteinFormats.unflatten(DLProteinFormats.Atom14(), rec.AAs, chain_letters, rec.resinds, at14)
    ProteinChains.writepdb("pdbs/recon_noise_$(i).pdb", struc)
end

for i in 1:5
    ϵs = CUDA.randn(Float32, LATENT_D, size(local_atoms, 2))
    z, μs = encode_latent(model, local_atoms, ϵs; noise_scale=0.15f0)
    x̂ = decode_latent(model, z)
    x̂3d = reshape(x̂, 3, 11, :)
    global_atom11 = global_atom14(rec.locs, rec.rots, cpu(x̂3d))
    at14 = cat(global_ncac ./ 10, global_atom11, dims = 2) #nm
    println(atom14_to_aacodes(at14))
    struc = DLProteinFormats.unflatten(DLProteinFormats.Atom14(), rec.AAs, chain_letters, rec.resinds, at14)
    ProteinChains.writepdb("pdbs/recon_morenoise_$(i).pdb", struc)
end

#From pure noise. Should be bad and clashy and the oxygens in nasty places.
for i in 1:5
    z = CUDA.randn(Float32, LATENT_D, size(local_atoms, 2))
    x̂ = decode_latent(model, z)
    x̂3d = reshape(x̂, 3, 11, :)
    global_atom11 = global_atom14(rec.locs, rec.rots, cpu(x̂3d))
    at14 = cat(global_ncac ./ 10, global_atom11, dims = 2) #nm
    println(atom14_to_aacodes(at14))
    struc = DLProteinFormats.unflatten(DLProteinFormats.Atom14(), int_seq_from_at14(at14), chain_letters, rec.resinds, at14)
    ProteinChains.writepdb("pdbs/pure_noise_$(i).pdb", struc)
end
