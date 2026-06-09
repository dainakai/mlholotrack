using Pkg
const PROJECT_DIR = normpath(joinpath(@__DIR__, ".."))
Pkg.activate(PROJECT_DIR)

#=
depthdetect.jl

概要:
    src/depthdetect_depth.jl と同じ入力から、粒子ごとの depth を推定して
    runs/C000H001S0011/tracks_with_diam_depth.csv に出力する高速版です。

    デフォルトでは元スクリプトと同じ設定で動きます。

        julia src/depthdetect.jl

    または、Julia REPL / 別スクリプトから以下のように読み込んでも、その場で実行します。

        include("src/depthdetect.jl")

デフォルト設定:
    --mode=run
        本番実行モードです。検証やベンチマークではなく、CSV を出力します。

    --scenenum=11
        元コードと同じ C000H001S0011 を処理します。

    --device=1
        1 番目の CUDA device を使います。Julia/CUDA.jl の device 番号は 1 始まりです。

    --row-limit=0
        tracks_with_diameter.csv の全行を読みます。

    --frames=0
        全 frame を処理します。trackdf は画像パス順に並んでいる前提です。

    --slices=0
        variables.yaml の slices をそのまま使います。scenenum=11 では 1024 です。

    --priter=10
        元コードと同じ phase retrieval iteration 数です。

    --output=""
        空文字の場合、元コードと同じ
        runs/C000H001S0011/tracks_with_diam_depth.csv
        に出力します。上書きに注意してください。

高速化の内容:
    元コードは frame ごとに 1024 x 1024 x 1024 の d_vol を作り、
    その後 track ごとに ROI の focus measure を計算します。

    このスクリプトでは Z 探索範囲は変えずに、slice を 1 枚ずつ再構成し、
    その slice に対して frame 内の全 ROI の score を GPU kernel で更新します。
    そのため full d_vol を保持せず、track ごとの小さな GPU reduction/kernel 起動も避けます。

    さらに transfer function を unshifted layout に変換しておき、slice ごとの
    ifftshift を省いています。これは FFT layout の変換であり、Z 範囲や dz は変えません。

検証モード:
    元コード相当の d_vol 方式と streaming 方式の best slice を比較します。
    full dataset で validate すると重いので、通常は frame/行数を絞ってください。

        julia src/depthdetect.jl \
          --mode=validate --device=2 --slices=1024 \
          --only-file=004472.png --warmups=1 --repeats=1

    または先頭から一定行だけ読む場合:

        julia src/depthdetect.jl \
          --mode=validate --device=2 --slices=1024 \
          --row-limit=800 --warmups=1 --repeats=1

ベンチマークモード:
    streaming 方式だけを実行し、hologram 作成時間と depth scoring 時間を分けて表示します。

        julia src/depthdetect.jl \
          --mode=bench --device=2 --slices=1024 \
          --row-limit=10000 --frames=10 --warmups=1

部分実行:
    動作確認で一部だけ処理したい場合は frames / row-limit / output を指定します。

        julia src/depthdetect.jl \
          --mode=run --device=2 --slices=16 \
          --row-limit=500 --frames=2 \
          --output=tmp/depthdetect_optim/test_depthdetect_new.csv

主なオプション:
    --mode=run|validate|bench
    --scenenum=11
    --device=2
    --frames=0
        0 なら全 frame、正の整数なら先頭からその frame 数だけ処理します。
    --slices=0
        0 なら variables.yaml の slices、正の整数ならその枚数だけ処理します。
        本番では 0 または 1024 を使ってください。
    --row-limit=0
        0 なら全 CSV 行、正の整数なら先頭からその行数だけ読みます。
    --only-file=004472.png
        指定した file の行だけ CSV から読みます。検証・ベンチ用です。
    --output=PATH
        run モードの出力先です。未指定なら元コードと同じ出力先です。
    --warmups=1
        validate / bench の測定前 warmup 回数です。
    --repeats=1
        validate の繰り返し回数です。

注意:
    いくつかの representative frame では元コード相当の best slice と一致確認済みですが、
    GPU reduction の足し上げ順が変わるため、score の丸めまで byte-for-byte 同一であることは
    目的にしていません。最終出力に入る slice/depth_um は検証した範囲で一致しています。
=#

using CUDA
using CUDA.CUFFT
using CSV
using DataFrames
using DelimitedFiles
using Images
using LinearAlgebra
using ParticleHolography
using Printf
using ProgressMeter
using Statistics
using YAML

const DEFAULT_CUDA_DEVICE_INDEX = 1
const METHOD_MEAN = UInt8(1)
const METHOD_TAMURA = UInt8(2)
const METHOD_SOBEL = UInt8(3)

Base.@kwdef mutable struct Options
    mode::String = "run"
    scenenum::Int = 11
    device::Int = DEFAULT_CUDA_DEVICE_INDEX
    frames::Int = 0
    slices::Int = 0
    row_limit::Int = 0
    compare_tracks::Int = 0
    priter::Int = 10
    output::String = ""
    warmups::Int = 0
    repeats::Int = 1
    only_file::String = ""
end

struct SceneConfig
    date::String
    bundlenum::Int
    glassplatetovolume::Float64
    imgext::String
end

mutable struct StreamContext
    padded::CuArray{ComplexF32,2}
    freq::CuArray{ComplexF32,2}
    field::CuArray{ComplexF32,2}
    fft_plan
    ifft_plan
end

function parse_args(args)
    opt = Options()
    for arg in args
        if !startswith(arg, "--") || !occursin("=", arg)
            error("Arguments must use --key=value, got: $arg")
        end
        key, value = split(arg[3:end], "=", limit=2)
        if key == "mode"
            opt.mode = value
        elseif key == "scenenum"
            opt.scenenum = parse(Int, value)
        elseif key == "device"
            opt.device = parse(Int, value)
        elseif key == "frames"
            opt.frames = parse(Int, value)
        elseif key == "slices"
            opt.slices = parse(Int, value)
        elseif key == "row-limit"
            opt.row_limit = parse(Int, value)
        elseif key == "compare-tracks"
            opt.compare_tracks = parse(Int, value)
        elseif key == "priter"
            opt.priter = parse(Int, value)
        elseif key == "output"
            opt.output = value
        elseif key == "warmups"
            opt.warmups = parse(Int, value)
        elseif key == "repeats"
            opt.repeats = parse(Int, value)
        elseif key == "only-file"
            opt.only_file = value
        else
            error("Unknown argument: --$key")
        end
    end
    return opt
end

function scene_config(scenenum::Integer)
    if scenenum == 2
        return SceneConfig("260419", 40, 10530.0, "bmp")
    elseif scenenum == 11
        return SceneConfig("260106", 10, 10000.0, "png")
    else
        error("Invalid scenenum: $scenenum")
    end
end

function select_cuda_device!(device_index::Integer)
    devices = collect(CUDA.devices())
    length(devices) >= device_index ||
        error("CUDA device $device_index was requested, but only $(length(devices)) device(s) are visible")
    CUDA.device!(devices[device_index])
    @info "Using CUDA device" index=device_index name=CUDA.name(CUDA.device())
end

function normalized_image_name(file, imgext::AbstractString)
    return splitext(String(file))[1] * "." * imgext
end

function load_one_file_tracks(path::AbstractString, only_file::AbstractString)
    files = String[]
    x1s = Float64[]
    y1s = Float64[]
    x2s = Float64[]
    y2s = Float64[]
    diams = Float64[]
    found = false

    for row in CSV.Rows(path)
        file = String(row.file)
        if file == only_file
            found = true
            push!(files, file)
            push!(x1s, parse(Float64, row.x1))
            push!(y1s, parse(Float64, row.y1))
            push!(x2s, parse(Float64, row.x2))
            push!(y2s, parse(Float64, row.y2))
            push!(diams, parse(Float64, row.diameter_um))
        elseif found
            break
        end
    end
    isempty(files) && error("No rows found for file=$only_file in $path")
    return DataFrame(file=files, x1=x1s, y1=y1s, x2=x2s, y2=y2s, diameter_um=diams)
end

function load_tracks(path::AbstractString, row_limit::Integer, only_file::AbstractString="")
    if !isempty(only_file)
        return load_one_file_tracks(path, only_file)
    end
    if row_limit > 0
        return CSV.read(path, DataFrame; limit=row_limit)
    end
    return CSV.read(path, DataFrame)
end

function contiguous_frame_ranges(files, imgext::AbstractString; max_frames::Integer=0)
    ranges = UnitRange{Int}[]
    isempty(files) && return ranges

    start_idx = 1
    prev = normalized_image_name(files[1], imgext)
    for i in 2:length(files)
        fi = normalized_image_name(files[i], imgext)
        if fi != prev
            push!(ranges, start_idx:(i - 1))
            max_frames > 0 && length(ranges) >= max_frames && return ranges
            start_idx = i
            prev = fi
        end
    end
    push!(ranges, start_idx:length(files))
    if max_frames > 0 && length(ranges) > max_frames
        resize!(ranges, max_frames)
    end
    return ranges
end

function transfer_setup(config::SceneConfig, opt::Options)
    variables = YAML.load_file(joinpath(config.date, "variables.yaml"))
    coeffs = readdlm(joinpath(config.date, "02_calibration", "C000H001S" * lpad(config.bundlenum, 4, '0'), "coeffs.txt"))[:, 1]
    focaldists = readdlm(joinpath(config.date, "02_calibration", "C000H001S" * lpad(config.bundlenum, 4, '0'), "focal_adjustment.txt"))[:, 1]

    λ = variables["lambda"]
    Δx = variables["dx"]
    Δz = variables["dz"]
    datlen = variables["datlen"]
    yaml_slices = variables["slices"]
    slices = opt.slices > 0 ? min(opt.slices, yaml_slices) : yaml_slices
    z0 = focaldists[1] + config.glassplatetovolume
    prz = focaldists[2]

    d_sqr = cu_transfer_sqrt_arr(datlen, λ, Δx)
    d_sqr2 = cu_transfer_sqrt_arr(datlen * 2, λ, Δx)
    d_tf = cu_transfer(-z0, datlen * 2, λ, d_sqr2)
    d_slice = cu_transfer(-Δz, datlen * 2, λ, d_sqr2)
    d_pr = cu_transfer(prz, datlen, λ, d_sqr)
    d_pr_inv = cu_transfer(-prz, datlen, λ, d_sqr)

    d_tf_unshifted = CuTransfer(CUFFT.ifftshift(d_tf.data))
    d_slice_unshifted = CuTransfer(CUFFT.ifftshift(d_slice.data))

    return (; variables, coeffs, focaldists, Δz, datlen, slices, z0, d_tf, d_slice,
            d_tf_unshifted, d_slice_unshifted, d_pr, d_pr_inv)
end

function make_stream_context(datlen::Integer)
    padlen = datlen * 2
    padded = CUDA.zeros(ComplexF32, padlen, padlen)
    freq = similar(padded)
    field = similar(padded)
    fft_plan = plan_fft(padded)
    ifft_plan = plan_ifft(freq)
    return StreamContext(padded, freq, field, fft_plan, ifft_plan)
end

function pad_wavefront!(padded::CuArray{ComplexF32,2}, wavefront::CuArray{ComplexF32,2}, datlen::Integer)
    padlen = datlen * 2
    startidx = (padlen - datlen) ÷ 2 + 1
    fill!(padded, ComplexF32(mean(wavefront)))
    padded[startidx:(startidx + datlen - 1), startidx:(startidx + datlen - 1)] .= wavefront
    return padded
end

@inline function _intensity_from_field(field, y::Int32, x::Int32, offset::Int32)
    @inbounds z = field[Int(y + offset), Int(x + offset)]
    v = Float32(real(z) * real(z) + imag(z) * imag(z))
    return ifelse(v > 1.0f0, 1.0f0, v)
end

function _score_slice_kernel!(best_score, best_slice, field, x1s, y1s, x2s, y2s, methods,
                              ntracks::Int32, slice_idx::Int32, offset::Int32)
    ri = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if ri <= ntracks
        @inbounds begin
            x1 = x1s[ri]
            y1 = y1s[ri]
            x2 = x2s[ri]
            y2 = y2s[ri]
            method = methods[ri]
        end
        w = x2 - x1 + Int32(1)
        h = y2 - y1 + Int32(1)
        area = Float32(w * h)
        score = 0.0f0

        if method == METHOD_MEAN
            sumv = 0.0f0
            for x in x1:x2
                for y in y1:y2
                    sumv += _intensity_from_field(field, y, x, offset)
                end
            end
            score = sumv / area
            @inbounds if score < best_score[ri]
                best_score[ri] = score
                best_slice[ri] = slice_idx
            end
        elseif method == METHOD_TAMURA
            sumv = 0.0f0
            sumsq = 0.0f0
            for x in x1:x2
                for y in y1:y2
                    v = _intensity_from_field(field, y, x, offset)
                    sumv += v
                    sumsq += v * v
                end
            end
            μ = sumv / area
            μ2 = sumsq / area
            score = sqrt(max(μ2 - μ * μ, 0.0f0)) / μ
            @inbounds if score > best_score[ri]
                best_score[ri] = score
                best_slice[ri] = slice_idx
            end
        else
            sumg = 0.0f0
            if h > Int32(2) && w > Int32(2)
                for x in (x1 + Int32(1)):(x2 - Int32(1))
                    for y in (y1 + Int32(1)):(y2 - Int32(1))
                        a11 = _intensity_from_field(field, y - Int32(1), x - Int32(1), offset)
                        a12 = _intensity_from_field(field, y - Int32(1), x, offset)
                        a13 = _intensity_from_field(field, y - Int32(1), x + Int32(1), offset)
                        a21 = _intensity_from_field(field, y, x - Int32(1), offset)
                        a23 = _intensity_from_field(field, y, x + Int32(1), offset)
                        a31 = _intensity_from_field(field, y + Int32(1), x - Int32(1), offset)
                        a32 = _intensity_from_field(field, y + Int32(1), x, offset)
                        a33 = _intensity_from_field(field, y + Int32(1), x + Int32(1), offset)
                        gx = -a11 + a13 - 2.0f0 * a21 + 2.0f0 * a23 - a31 + a33
                        gy =  a11 + 2.0f0 * a12 + a13 - a31 - 2.0f0 * a32 - a33
                        sumg += gx * gx + gy * gy
                    end
                end
            end
            score = sumg / area
            @inbounds if score > best_score[ri]
                best_score[ri] = score
                best_slice[ri] = slice_idx
            end
        end
    end
    return nothing
end

function roi_arrays_for_range(trackdf::DataFrame, rows::UnitRange{Int}, datlen::Integer)
    n = length(rows)
    x1s = Vector{Int32}(undef, n)
    y1s = Vector{Int32}(undef, n)
    x2s = Vector{Int32}(undef, n)
    y2s = Vector{Int32}(undef, n)
    methods = Vector{UInt8}(undef, n)

    x1col = trackdf.x1
    y1col = trackdf.y1
    x2col = trackdf.x2
    y2col = trackdf.y2
    diamcol = trackdf.diameter_um

    for (j, ri) in enumerate(rows)
        x1s[j] = Int32(max(floor(Int, x1col[ri]) + 1, 1))
        y1s[j] = Int32(max(floor(Int, y1col[ri]) + 1, 1))
        x2s[j] = Int32(min(ceil(Int, x2col[ri]) + 1, datlen))
        y2s[j] = Int32(min(ceil(Int, y2col[ri]) + 1, datlen))
        diam = diamcol[ri]
        methods[j] = diam <= 60 ? METHOD_MEAN : (diam <= 160 ? METHOD_TAMURA : METHOD_SOBEL)
    end
    return x1s, y1s, x2s, y2s, methods
end

function stream_depth_slices_for_frame(trackdf::DataFrame, rows::UnitRange{Int}, d_holo::CuWavefront{ComplexF32},
                                       d_tf_unshifted::CuTransfer{ComplexF32}, d_slice_unshifted::CuTransfer{ComplexF32},
                                       ctx::StreamContext, datlen::Integer, slices::Integer)
    ntracks = length(rows)
    ntracks == 0 && return Int[]

    x1s, y1s, x2s, y2s, methods = roi_arrays_for_range(trackdf, rows, datlen)
    d_x1s = CuArray(x1s)
    d_y1s = CuArray(y1s)
    d_x2s = CuArray(x2s)
    d_y2s = CuArray(y2s)
    d_methods = CuArray(methods)

    best_init = Vector{Float32}(undef, ntracks)
    for i in 1:ntracks
        best_init[i] = methods[i] == METHOD_MEAN ? Float32(Inf) : -Float32(Inf)
    end
    d_best_score = CuArray(best_init)
    d_best_slice = CUDA.fill(Int32(1), ntracks)

    pad_wavefront!(ctx.padded, d_holo.data, datlen)
    mul!(ctx.freq, ctx.fft_plan, ctx.padded)
    ctx.freq .*= d_tf_unshifted.data

    threads = 256
    blocks = cld(ntracks, threads)
    offset = Int32(datlen ÷ 2)
    for zi in 1:slices
        mul!(ctx.field, ctx.ifft_plan, ctx.freq)
        @cuda threads=threads blocks=blocks _score_slice_kernel!(
            d_best_score, d_best_slice, ctx.field, d_x1s, d_y1s, d_x2s, d_y2s, d_methods,
            Int32(ntracks), Int32(zi), offset,
        )
        zi < slices && (ctx.freq .*= d_slice_unshifted.data)
    end
    CUDA.synchronize()
    return Int.(Array(d_best_slice))
end

function _sobel_cuda_kernel!(out, arr, h, w)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if i <= h && j <= w
        if 1 < i < h && 1 < j < w
            @inbounds begin
                a11 = arr[i - 1, j - 1]; a12 = arr[i - 1, j]; a13 = arr[i - 1, j + 1]
                a21 = arr[i, j - 1];                         a23 = arr[i, j + 1]
                a31 = arr[i + 1, j - 1]; a32 = arr[i + 1, j]; a33 = arr[i + 1, j + 1]

                gx = -a11 + a13 - 2f0 * a21 + 2f0 * a23 - a31 + a33
                gy =  a11 + 2f0 * a12 + a13 - a31 - 2f0 * a32 - a33

                out[i, j] = gx * gx + gy * gy
            end
        else
            @inbounds out[i, j] = zero(eltype(out))
        end
    end
    return nothing
end

function cu_sobel(arr::CUDA.CuArray{T,2}) where {T<:AbstractFloat}
    h, w = size(arr)
    out = similar(arr)
    threads = (16, 16)
    blocks = (cld(h, threads[1]), cld(w, threads[2]))
    @cuda threads=threads blocks=blocks _sobel_cuda_kernel!(out, arr, h, w)
    return mean(out)
end

function _ifft_and_abs_shifted(fftholo)
    return fftholo |> CUFFT.ifftshift |> CUFFT.ifft .|> (x -> abs2(x)) .|> (x -> clamp(x, 0.0, 1.0))
end

function cu_2d_pad(inarr)
    inlen = size(inarr, 1)
    outarr = CUDA.zeros(ComplexF32, 2 * inlen, 2 * inlen)
    outlen = 2 * inlen
    meaninarr = mean(inarr)
    outarr .= ComplexF32(meaninarr)
    outarr[(outlen ÷ 4 + 1):(outlen ÷ 4 + inlen), (outlen ÷ 4 + 1):(outlen ÷ 4 + inlen)] .= ComplexF32.(inarr)
    return outarr
end

function cu_get_reconst_vol_padded_reference!(vol, wavefront::CuWavefront{ComplexF32},
                                              transfer_front::CuTransfer{ComplexF32},
                                              transfer_dz::CuTransfer{ComplexF32},
                                              slices::Integer)
    datlen = size(vol, 1)
    offset = datlen ÷ 2
    fftholo = CUFFT.fftshift(CUFFT.fft(cu_2d_pad(wavefront.data)))
    fftholo .= fftholo .* transfer_front.data

    tmparr = _ifft_and_abs_shifted(fftholo)
    vol[:, :, 1] .= tmparr[(offset + 1):(offset + datlen), (offset + 1):(offset + datlen)]

    for i in 2:slices
        fftholo .= fftholo .* transfer_dz.data
        tmparr .= _ifft_and_abs_shifted(fftholo)
        vol[:, :, i] .= tmparr[(offset + 1):(offset + datlen), (offset + 1):(offset + datlen)]
    end
    return nothing
end

function reference_depth_slices_for_frame(trackdf::DataFrame, rows::UnitRange{Int}, d_holo::CuWavefront{ComplexF32},
                                          d_tf::CuTransfer{ComplexF32}, d_slice::CuTransfer{ComplexF32},
                                          datlen::Integer, slices::Integer)
    d_vol = CuArray{Float32}(undef, datlen, datlen, slices)
    cu_get_reconst_vol_padded_reference!(d_vol, d_holo, d_tf, d_slice, slices)

    out = Vector{Int}(undef, length(rows))
    for (j, ri) in enumerate(rows)
        x1 = max(floor(Int, trackdf.x1[ri]) + 1, 1)
        y1 = max(floor(Int, trackdf.y1[ri]) + 1, 1)
        x2 = min(ceil(Int, trackdf.x2[ri]) + 1, datlen)
        y2 = min(ceil(Int, trackdf.y2[ri]) + 1, datlen)
        diam = trackdf.diameter_um[ri]
        roi = d_vol[y1:y2, x1:x2, :]

        if diam <= 60
            prof = vec(mean(roi, dims=(1, 2)))
            out[j] = findmin(prof)[2]
        elseif diam <= 160
            μ = mean(roi, dims=(1, 2))
            μ2 = mean(abs2, roi, dims=(1, 2))
            prof = vec(sqrt.(max.(μ2 .- μ .^ 2, 0f0)) ./ μ)
            out[j] = findmax(Array(prof))[2]
        else
            prof = [cu_sobel(d_vol[y1:y2, x1:x2, i]) for i in 1:slices]
            out[j] = findmax(prof)[2]
        end
    end
    CUDA.synchronize()
    return out
end

function load_hologram_pair(fi::AbstractString, holo1dir::AbstractString, holo2dir::AbstractString, coeffs)
    img1 = cu(load_gray2float(joinpath(holo1dir, fi)))
    img2 = cu(quadratic_distortion_correction(load_gray2float(joinpath(holo2dir, fi)), coeffs))
    return img1, img2
end

function compute_holo(fi::AbstractString, holo1dir::AbstractString, holo2dir::AbstractString, coeffs,
                      d_pr, d_pr_inv, priter::Integer, datlen::Integer)
    img1, img2 = load_hologram_pair(fi, holo1dir, holo2dir, coeffs)
    return cu_phase_retrieval_holo(img1, img2, d_pr, d_pr_inv, priter, datlen)
end

function validate(opt::Options)
    config = scene_config(opt.scenenum)
    scene = "C000H001S" * lpad(string(opt.scenenum), 4, "0")
    track_path = joinpath("runs", scene, "tracks_with_diameter.csv")
    trackdf = load_tracks(track_path, opt.row_limit, opt.only_file)
    setup = transfer_setup(config, opt)
    ctx = make_stream_context(setup.datlen)

    holo1dir = joinpath(config.date, "01_bkgrem", "C002H001S" * lpad(string(opt.scenenum), 4, "0"))
    holo2dir = joinpath(config.date, "01_bkgrem", "C001H001S" * lpad(string(opt.scenenum), 4, "0"))
    ranges = contiguous_frame_ranges(trackdf.file, config.imgext; max_frames=1)
    isempty(ranges) && error("No rows loaded from $track_path")

    rows = ranges[1]
    if opt.compare_tracks > 0
        rows = first(rows):min(last(rows), first(rows) + opt.compare_tracks - 1)
    end
    fi = normalized_image_name(trackdf.file[first(rows)], config.imgext)
    @info "Validating one frame" file=fi rows=length(rows) slices=setup.slices
    d_holo = compute_holo(fi, holo1dir, holo2dir, setup.coeffs, setup.d_pr, setup.d_pr_inv, opt.priter, setup.datlen)

    ref = Int[]
    fast = Int[]
    for warmup in 1:opt.warmups
        @info "Warmup validation" warmup=warmup
        ref = reference_depth_slices_for_frame(trackdf, rows, d_holo, setup.d_tf, setup.d_slice, setup.datlen, setup.slices)
        fast = stream_depth_slices_for_frame(trackdf, rows, d_holo, setup.d_tf_unshifted, setup.d_slice_unshifted, ctx, setup.datlen, setup.slices)
        ref == fast || error("Warmup validation failed")
    end

    for repeat in 1:opt.repeats
        CUDA.@sync ref_time = @elapsed ref = reference_depth_slices_for_frame(
            trackdf, rows, d_holo, setup.d_tf, setup.d_slice, setup.datlen, setup.slices,
        )
        CUDA.@sync stream_time = @elapsed fast = stream_depth_slices_for_frame(
            trackdf, rows, d_holo, setup.d_tf_unshifted, setup.d_slice_unshifted, ctx, setup.datlen, setup.slices,
        )

        mismatches = findall(ref .!= fast)
        @printf("repeat=%d reference_time_sec=%.6f stream_time_sec=%.6f rows=%d slices=%d mismatches=%d\n",
                repeat, ref_time, stream_time, length(rows), setup.slices, length(mismatches))
        if !isempty(mismatches)
            for idx in first(mismatches, min(length(mismatches), 10))
                @printf("  local_row=%d csv_row=%d ref=%d stream=%d diam=%.3f file=%s\n",
                        idx, rows[idx], ref[idx], fast[idx], trackdf.diameter_um[rows[idx]], String(trackdf.file[rows[idx]]))
            end
            error("Validation failed")
        end
    end
    return nothing
end

function bench_fast(opt::Options)
    config = scene_config(opt.scenenum)
    scene = "C000H001S" * lpad(string(opt.scenenum), 4, "0")
    track_path = joinpath("runs", scene, "tracks_with_diameter.csv")
    trackdf = load_tracks(track_path, opt.row_limit, opt.only_file)
    setup = transfer_setup(config, opt)
    ctx = make_stream_context(setup.datlen)

    holo1dir = joinpath(config.date, "01_bkgrem", "C002H001S" * lpad(string(opt.scenenum), 4, "0"))
    holo2dir = joinpath(config.date, "01_bkgrem", "C001H001S" * lpad(string(opt.scenenum), 4, "0"))
    ranges = contiguous_frame_ranges(trackdf.file, config.imgext; max_frames=opt.frames)
    isempty(ranges) && error("No frame ranges loaded")

    for warmup in 1:opt.warmups
        rows = ranges[1]
        fi = normalized_image_name(trackdf.file[first(rows)], config.imgext)
        @info "Warmup bench" warmup=warmup file=fi rows=length(rows) slices=setup.slices
        d_holo = compute_holo(fi, holo1dir, holo2dir, setup.coeffs, setup.d_pr, setup.d_pr_inv, opt.priter, setup.datlen)
        stream_depth_slices_for_frame(trackdf, rows, d_holo, setup.d_tf_unshifted, setup.d_slice_unshifted, ctx, setup.datlen, setup.slices)
    end

    holo_times = Float64[]
    stream_times = Float64[]
    @printf("bench_frames=%d slices=%d\n", length(ranges), setup.slices)
    for (frame_idx, rows) in enumerate(ranges)
        fi = normalized_image_name(trackdf.file[first(rows)], config.imgext)
        d_holo_ref = Ref{Any}()
        CUDA.@sync holo_time = @elapsed begin
            d_holo_ref[] = compute_holo(fi, holo1dir, holo2dir, setup.coeffs, setup.d_pr, setup.d_pr_inv, opt.priter, setup.datlen)
        end
        CUDA.@sync stream_time = @elapsed begin
            stream_depth_slices_for_frame(trackdf, rows, d_holo_ref[]::CuWavefront{ComplexF32},
                                          setup.d_tf_unshifted, setup.d_slice_unshifted, ctx, setup.datlen, setup.slices)
        end
        push!(holo_times, holo_time)
        push!(stream_times, stream_time)
        @printf("frame=%d file=%s rows=%d holo_sec=%.6f stream_sec=%.6f total_sec=%.6f\n",
                frame_idx, fi, length(rows), holo_time, stream_time, holo_time + stream_time)
    end
    @printf("avg_holo_sec=%.6f avg_stream_sec=%.6f avg_total_sec=%.6f estimated_10917_frames_hours=%.3f\n",
            mean(holo_times), mean(stream_times), mean(holo_times) + mean(stream_times),
            (mean(holo_times) + mean(stream_times)) * 10917 / 3600)
    return nothing
end

function run_fast(opt::Options)
    config = scene_config(opt.scenenum)
    scene = "C000H001S" * lpad(string(opt.scenenum), 4, "0")
    track_path = joinpath("runs", scene, "tracks_with_diameter.csv")
    trackdf = load_tracks(track_path, opt.row_limit, opt.only_file)
    setup = transfer_setup(config, opt)
    ctx = make_stream_context(setup.datlen)

    holo1dir = joinpath(config.date, "01_bkgrem", "C002H001S" * lpad(string(opt.scenenum), 4, "0"))
    holo2dir = joinpath(config.date, "01_bkgrem", "C001H001S" * lpad(string(opt.scenenum), 4, "0"))
    ranges = contiguous_frame_ranges(trackdf.file, config.imgext; max_frames=opt.frames)

    trackdf.slice = fill(0, nrow(trackdf))
    trackdf.depth_um = fill(0.0, nrow(trackdf))
    @info "Running streaming depth detection" frames=length(ranges) rows=sum(length, ranges) slices=setup.slices

    total_time = @elapsed begin
        @showprogress for rows in ranges
            fi = normalized_image_name(trackdf.file[first(rows)], config.imgext)
            d_holo = compute_holo(fi, holo1dir, holo2dir, setup.coeffs, setup.d_pr, setup.d_pr_inv, opt.priter, setup.datlen)
            best = stream_depth_slices_for_frame(
                trackdf, rows, d_holo, setup.d_tf_unshifted, setup.d_slice_unshifted, ctx, setup.datlen, setup.slices,
            )
            for (j, ri) in enumerate(rows)
                trackdf.slice[ri] = best[j]
                trackdf.depth_um[ri] = (best[j] - 1) * setup.Δz + setup.z0
            end
        end
    end

    outpath = isempty(opt.output) ? joinpath("runs", scene, "tracks_with_diam_depth.csv") : opt.output
    outdir = dirname(outpath)
    !isempty(outdir) && mkpath(outdir)
    processed_indices = reduce(vcat, (collect(rows) for rows in ranges); init=Int[])
    outdf = length(processed_indices) == nrow(trackdf) ? trackdf : trackdf[processed_indices, :]
    CSV.write(outpath, outdf)
    @printf("processed_frames=%d processed_rows=%d slices=%d elapsed_sec=%.6f output=%s\n",
            length(ranges), sum(length, ranges), setup.slices, total_time, outpath)
    return nothing
end

function main()
    opt = parse_args(ARGS)
    select_cuda_device!(opt.device)
    if opt.mode == "validate"
        validate(opt)
    elseif opt.mode == "bench"
        bench_fast(opt)
    elseif opt.mode == "run"
        run_fast(opt)
    else
        error("Unknown mode: $(opt.mode). Use validate, bench, or run.")
    end
end

cd(PROJECT_DIR) do
    main()
end
