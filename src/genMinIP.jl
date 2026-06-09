using ParticleHolography
using CUDA
using Images
using Glob
using DelimitedFiles
using YAML
using ProgressMeter
using FixedPointNumbers
using Statistics
using CUDA.CUFFT

const DEFAULT_CUDA_DEVICE_INDEX = parse(Int, get(ENV, "JULIA_CUDA_DEVICE", "1"))
function select_cuda_device!(device_index::Integer=DEFAULT_CUDA_DEVICE_INDEX)
    devices = collect(CUDA.devices())
    length(devices) >= device_index ||
        error("CUDA device $device_index was requested, but only $(length(devices)) device(s) are visible")
    CUDA.device!(devices[device_index])
    @info "Using CUDA device" index=device_index name=CUDA.name(CUDA.device())
end

function _dilate_3d!(dilated, vol, datlen, slices)
    x = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    y = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    z = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if x>1 && x<datlen && y>1 && y<datlen && z>0 && z<=slices
        @inbounds dilated[y,x,z] = vol[y-1,x-1,z] || vol[y-1,x,z] || vol[y-1,x+1,z] || vol[y,x-1,z] || vol[y,x,z] || vol[y,x+1,z] || vol[y+1,x-1,z] || vol[y+1,x,z] || vol[y+1,x+1,z]
    end
    return nothing
end

function cu_dilate(vol::CuArray{Bool,3})
    datlen = size(vol, 1)
    slices = size(vol, 3)
    dilated = CUDA.fill(false, (datlen, datlen, slices))
    threads = (32,32,1)
    blocks = cld.((datlen, datlen, slices), threads)
    @cuda threads=threads blocks=blocks _dilate_3d!(dilated, vol, datlen, slices)
    return dilated
end

function cu_2d_pad(inarr)
    inlen = size(inarr, 1)
    outarr = CUDA.zeros(ComplexF32, 2*inlen, 2*inlen)
    outlen = 2*inlen
    meaninarr = mean(inarr)

    outarr .= ComplexF32(meaninarr)
    outarr[(outlen÷4+1):(outlen÷4+inlen), (outlen÷4+1):(outlen÷4+inlen)] .= ComplexF32.(inarr)

    return outarr
end

function _normedfloat_to_N0f8(val::AbstractFloat)
    return reinterpret(N0f8, round(UInt8, clamp(val, 0.0, 1.0) * 255))
end

function _ifft_and_abs(fftholo)
    return fftholo |> CUFFT.ifftshift |> CUFFT.ifft .|> (x -> abs2(x)) .|> (x -> clamp(x, 0.0, 1.0)) .|> _normedfloat_to_N0f8
end

function cu_get_reconst_vol_and_xyprojection_padded(wavefront::CuWavefront{ComplexF32}, transfer_front::CuTransfer{ComplexF32}, transfer_dz::CuTransfer{ComplexF32}, slices::Int, return_type::Type=N0f8)
    # @assert size(wavefront.data) == size(transfer_front.data) == size(transfer_dz.data) "All arrays must have the same size. Got $(size(wavefront.data)), $(size(transfer_front.data)), $(size(transfer_dz.data))."

    vol = CuArray{N0f8}(undef, 1024, 1024, slices)

    fftholo = CUFFT.fftshift(CUFFT.fft(cu_2d_pad(wavefront.data)))
    fftholo .= fftholo .* transfer_front.data

    tmparr = _ifft_and_abs(fftholo)
    vol[:, :, 1] .= tmparr[512+1:1536, 512+1:1536]

    for i in 2:slices
        fftholo .= fftholo .* transfer_dz.data
        tmparr .= _ifft_and_abs(fftholo)
        vol[:, :, i] .= tmparr[512+1:1536, 512+1:1536]
    end

    xyprojection = CuArray{Float32}(undef, size(wavefront.data)...)
    threads = (32, 32)
    blocks = cld.((size(wavefront.data)[1], size(wavefront.data)[2]), threads)
    @cuda threads = threads blocks = blocks ParticleHolography._cu_get_xy_projection_from_vol!(xyprojection, vol, size(wavefront.data, 1), slices)

    return vol, xyprojection
end

function mean_padding(inarr, outlen)
    inlen = size(inarr, 1)
    outarr = CUDA.zeros(ComplexF32, outlen, outlen)
    meaninarr = mean(inarr)

    # outarr .= ComplexF32(meaninarr)
    fill!(outarr, ComplexF32(meaninarr))
    startidx = (outlen - inlen) ÷ 2 + 1
    outarr[startidx:(startidx+inlen-1), startidx:(startidx+inlen-1)] .= ComplexF32.(inarr)

    return CuWavefront(outarr)
end

function proc()
    # date = "251226"
    # bundlenum = 11
    # scenenum = 13
    backrem = true
    date = "260106"
    bundlenum = 10
    scenenum = 11
    println("Reconstruction for date=$date, scenenum=$scenenum, bundlenum=$bundlenum")

    select_cuda_device!()

    # dictsavedir = joinpath(date, "03_particles", "C000H001S"*lpad(scenenum, 4, '0'))
    # !isdir(dictsavedir) && mkpath(dictsavedir)

    # binsavedir = joinpath(date, "04_bin", "C000H001S"*lpad(scenenum, 4, '0'))
    # !isdir(binsavedir) && mkpath(binsavedir)

    xyprojsavedir = joinpath(date, "05_03_xyproj", "C000H001S"*lpad(scenenum, 4, '0'))
    !isdir(xyprojsavedir) && mkpath(xyprojsavedir)

    coeffs = readdlm(joinpath(date, "02_calibration", "C000H001S"*lpad(bundlenum, 4, '0'), "coeffs.txt"))[:,1]
    focaldists = readdlm(joinpath(date, "02_calibration", "C000H001S"*lpad(bundlenum, 4, '0'), "focal_adjustment.txt"))[:,1]

    imgdir = backrem ? "01_bkgrem" : "00_img"
    files1 = sort(glob(replace(joinpath(date, imgdir, "C002H001S"*lpad(scenenum, 4, '0'), "*.png"), "\\"=>"/")))
    files2 = sort(glob(replace(joinpath(date, imgdir, "C001H001S"*lpad(scenenum, 4, '0'), "*.png"), "\\"=>"/")))
    length(files1) == length(files2) ||
        error("Camera frame count mismatch: C002=$(length(files1)), C001=$(length(files2))")

    # maxprocimages = 10

    # display(files1)

    variables = YAML.load_file(joinpath(date, "variables.yaml"))

    # Parameters
    λ = variables["lambda"] # Wavelength [μm] 
    Δx = variables["dx"] # Pixel size [μm]
    Δz = variables["dz"] # Optical distance between the reconstructed slices [μm]
    datlen = variables["datlen"] # Data length
    slices = variables["slices"] # Number of slices
    # z0 = variables["bundlez0"]  # Optical distance between the hologram and the front surface of the reconstruction volume [μm]
    z0 = focaldists[1] + 10000.0 # 校正板はアクリルチェンバの外に配置しているため、再構成開始位置がアクリルチャンバ内になるように調整
    # z0 = focaldists[1] + 10530.0
    # z0 = focaldists[1] - Δz*slices/2.0

    # Parameters for phase retrieval holography
    # prz = variables["prz"] # Distance between the two holograms [μm]
    prz = focaldists[2]
    priter = 12 # Number of iterations of the Gerchberg-Saxton algorithm

    threshold = variables["threshold"]/255.0

    # Prepare the transfer functions
    d_sqr = cu_transfer_sqrt_arr(datlen, λ, Δx)
    d_sqr2 = cu_transfer_sqrt_arr(datlen*2, λ, Δx)
    d_tf = cu_transfer(-z0, datlen*2, λ, d_sqr2)
    d_slice = cu_transfer(-Δz, datlen*2, λ, d_sqr2)
    d_pr = cu_transfer(prz, datlen, λ, d_sqr)
    d_pr_inv = cu_transfer(-prz, datlen, λ, d_sqr)

    @showprogress for (idx, (path1, path2)) in enumerate(zip(files1, files2))
        img1 = cu(load_gray2float(path1))
        img2 = cu(quadratic_distortion_correction(load_gray2float(path2), coeffs))
        # img2 = cu(load_gray2float(path2))

        # Make a wavefront
        d_holo = cu_phase_retrieval_holo(img1, img2, d_pr, d_pr_inv, priter, datlen)

        d_holo2 = mean_padding(d_holo.data, datlen*2)

        xyproj = Array(cu_get_reconst_xyprojection(d_holo2, d_tf, d_slice, slices))[512+1:1536, 512+1:1536]

        # d_vol, xyprojection = cu_get_reconst_vol_and_xyprojection_padded(d_holo, d_tf, d_slice, slices)
        # d_bin_vol = d_vol .<= threshold
        # d_bin_vol .= cu_dilate(cu_dilate(d_bin_vol))

        # d_vol = add_dim(cu_get_reconst_xyprojection_mod(d_holo, d_tf, d_slice, slices))
        # d_bin_vol = d_vol .<= threshold
        # d_bin_vol .= cu_dilate(d_bin_vol)

        # particle_bbs = ParticleHolography.particle_bounding_boxes_3d(d_bin_vol)
        # particle_coords = particle_coor_diams(particle_bbs, d_vol)

        # filename = splitext(basename(path1))[1]
        # dictsave(joinpath(dictsavedir, filename*".json"), particle_coords)

        # xyproj = Array(xyprojection)
        # binimg = xyproj .<= threshold
        
        # save(joinpath(binsavedir, lpad(idx, 6, '0')*".png"), binimg)
        save(joinpath(xyprojsavedir, lpad(idx, 6, '0')*".png"), clamp.(xyproj, 0.0, 1.0))

    end
end

proc()
