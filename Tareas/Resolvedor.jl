using Plots
using Printf
using LinearAlgebra

# ==============================================================================
# 0. UTILIDADES GENERALES DE PL (Etiquetas, normalización, extracción y diagnóstico)
# ==============================================================================

"""
Devuelve los nombres de las variables de decisión (por defecto X1, X2, ...).
"""
function obtener_nombres_vars(num_vars::Int, nombres_vars)
    if isnothing(nombres_vars)
        return ["X$i" for i in 1:num_vars]
    end
    nombres = String.(nombres_vars)
    if length(nombres) != num_vars
        error("Se esperaban $num_vars nombres de variables, pero se recibieron $(length(nombres)).")
    end
    return nombres
end

"""
Devuelve las etiquetas de las restricciones (por defecto R1, R2, ...).
"""
function obtener_nombres_restricciones(num_restricciones::Int, nombres_restricciones)
    if isnothing(nombres_restricciones)
        return ["R$i" for i in 1:num_restricciones]
    end
    nombres = String.(nombres_restricciones)
    if length(nombres) != num_restricciones
        error("Se esperaban $num_restricciones nombres de restricciones, pero se recibieron $(length(nombres)).")
    end
    return nombres
end

"""
Normaliza las restricciones para asegurar que todos los valores de `b` sean >= 0.
Si b[i] < 0, multiplica la fila i por -1 e invierte el operador ('<=' <-> '>=').
Devuelve también `signos_norm` (+1 o -1) para mapear precios sombra al modelo original.
"""
function normalizar_restricciones(A, b, operadores)
    A_norm = copy(Float64.(A))
    b_norm = copy(Float64.(b))
    ops_norm = copy(String.(operadores))

    if size(A_norm, 1) != length(b_norm) || length(b_norm) != length(ops_norm)
        error("Las dimensiones de A, b y operadores no coinciden.")
    end

    signos_norm = ones(Float64, length(b_norm))

    for i in eachindex(b_norm)
        if b_norm[i] < -1e-9
            A_norm[i, :] .*= -1.0
            b_norm[i] *= -1.0
            signos_norm[i] = -1.0
            if ops_norm[i] == "<="
                ops_norm[i] = ">="
            elseif ops_norm[i] == ">="
                ops_norm[i] = "<="
            end
        elseif abs(b_norm[i]) <= 1e-9
            b_norm[i] = 0.0
        end
    end

    return A_norm, b_norm, ops_norm, signos_norm
end

"""
Extrae el vector solución `x` de tamaño `num_vars` a partir del tableau final
y (opcionalmente) del vector de índices de la base.
"""
function extraer_solucion(tableau, num_vars::Int; base=nothing)
    x = zeros(Float64, num_vars)
    if !isnothing(base)
        for (fila_base, col_base) in enumerate(base)
            if 1 <= col_base <= num_vars
                val = tableau[fila_base, end]
                x[col_base] = abs(val) < 1e-7 ? 0.0 : val
            end
        end
        return x
    end

    filas_usadas = Set{Int}()
    for j in 1:num_vars
        columna = tableau[1:end-1, j]
        if count(v -> abs(v) < 1e-7, columna) == length(columna) - 1 &&
           count(v -> abs(v - 1.0) < 1e-7, columna) == 1
            fila_base = findfirst(v -> abs(v - 1.0) < 1e-7, columna)
            if !(fila_base in filas_usadas)
                push!(filas_usadas, fila_base)
                val = tableau[fila_base, end]
                x[j] = abs(val) < 1e-7 ? 0.0 : val
            end
        end
    end
    return x
end

"""
Calcula precios sombra (variables duales) para las restricciones originales
cuando la base óptima tiene rango completo respecto al número de restricciones.
Si hay restricciones redundantes o matriz singular, devuelve `fill(NaN, m)`.
"""
function calcular_precios_sombra(c_vec, A_norm, ops_norm, signos_norm, base; objetivo=:max)
    num_restricciones, num_vars = size(A_norm)
    if length(base) != num_restricciones
        return fill(NaN, num_restricciones)
    end

    num_S = count(op -> op == "<=" || op == ">=", ops_norm)
    num_A = count(op -> op == ">=" || op == "=" || op == "==", ops_norm)
    cols_total = num_vars + num_S + num_A

    M_aug = zeros(Float64, num_restricciones, cols_total)
    M_aug[:, 1:num_vars] = A_norm
    idx_S = 1
    idx_A = 1
    for i in 1:num_restricciones
        if ops_norm[i] == "<="
            M_aug[i, num_vars + idx_S] = 1.0
            idx_S += 1
        elseif ops_norm[i] == ">="
            M_aug[i, num_vars + idx_S] = -1.0
            M_aug[i, num_vars + num_S + idx_A] = 1.0
            idx_S += 1
            idx_A += 1
        elseif ops_norm[i] == "=" || ops_norm[i] == "=="
            M_aug[i, num_vars + num_S + idx_A] = 1.0
            idx_A += 1
        end
    end

    if any(col -> col < 1 || col > num_vars + num_S, base)
        return fill(NaN, num_restricciones)
    end

    B = M_aug[:, base]
    c_B = [col <= num_vars ? c_vec[col] : 0.0 for col in base]

    try
        if abs(det(B)) < 1e-9
            return fill(NaN, num_restricciones)
        end
        y_norm = B' \ c_B
        y_orig = y_norm .* signos_norm
        return [abs(v) < 1e-7 ? 0.0 : v for v in y_orig]
    catch
        return fill(NaN, num_restricciones)
    end
end

"""
Analiza degeneración y óptimos alternativos a partir del tableau final.
"""
function diagnosticar_optimo(tableau, base, encabezados, num_vars::Int; cols_artificiales=Int[])
    filas, cols = size(tableau)
    set_base = Set(base)
    set_art = Set(cols_artificiales)

    vars_degeneradas = String[]
    for (fila_b, col_b) in enumerate(base)
        if abs(tableau[fila_b, end]) < 1e-7 && 1 <= col_b <= cols - 1
            push!(vars_degeneradas, encabezados[col_b])
        end
    end
    degenerada = !isempty(vars_degeneradas)

    optimos_alternativos = String[]
    bases_alternativas_degeneradas = String[]

    for j in 1:(cols - 1)
        if !(j in set_base) && !(j in set_art)
            if abs(tableau[end, j]) < 1e-7
                min_cociente = Inf
                for i in 1:(filas - 1)
                    if tableau[i, j] > 1e-7
                        coc = tableau[i, end] / tableau[i, j]
                        if coc < min_cociente
                            min_cociente = coc
                        end
                    end
                end
                if isfinite(min_cociente) && min_cociente > 1e-7
                    push!(optimos_alternativos, encabezados[j])
                elseif isfinite(min_cociente)
                    push!(bases_alternativas_degeneradas, encabezados[j])
                end
            end
        end
    end

    return (
        degenerada=degenerada,
        vars_degeneradas=vars_degeneradas,
        optimos_alternativos=optimos_alternativos,
        bases_alternativas_degeneradas=bases_alternativas_degeneradas
    )
end

"""
Imprime un reporte completo del resultado de Programación Lineal.
"""
function imprimir_reporte_detallado(;
    metodo,
    objetivo,
    estado,
    z,
    x,
    c,
    A,
    b,
    operadores,
    nombres_vars,
    nombres_restricciones,
    base,
    encabezados,
    costos_reducidos,
    holguras,
    precios_sombra,
    iteraciones,
    iter_fase1,
    iter_fase2,
    tiempo_ms,
    diag
)
    ancho = 86
    println("\n" * "="^ancho)
    println(" 📊 REPORTE DETALLADO DE RESULTADOS (PROGRAMACIÓN LINEAL)")
    println("="^ancho)

    @printf("  %-26s : %s\n", "Método utilizado", uppercase(string(metodo)))
    @printf("  %-26s : %s\n", "Tipo de objetivo", objetivo == :min ? "MINIMIZACIÓN" : "MAXIMIZACIÓN")
    @printf("  %-26s : %s\n", "Estado de la solución", uppercase(string(estado)))
    @printf("  %-26s : %.4f\n", "Valor óptimo (Z)", z)
    if metodo == :dos_fases
        @printf("  %-26s : %d (Fase 1: %d | Fase 2: %d)\n", "Iteraciones realizadas", iteraciones, iter_fase1, iter_fase2)
    else
        @printf("  %-26s : %d\n", "Iteraciones realizadas", iteraciones)
    end
    @printf("  %-26s : %.2f ms\n", "Tiempo de cómputo", tiempo_ms)

    vars_basicas_str = [encabezados[col] for col in base if 1 <= col <= length(encabezados) - 1]
    @printf("  %-26s : %s\n", "Base óptima final", join(vars_basicas_str, ", "))

    if diag.degenerada
        @printf("  %-26s : SÍ (en cero: %s)\n", "Solución degenerada", join(diag.vars_degeneradas, ", "))
    else
        @printf("  %-26s : NO\n", "Solución degenerada")
    end

    if !isempty(diag.optimos_alternativos)
        @printf("  %-26s : MÚLTIPLES ÓPTIMOS (puede entrar: %s)\n", "Unicidad del óptimo", join(diag.optimos_alternativos, ", "))
    elseif !isempty(diag.bases_alternativas_degeneradas)
        @printf("  %-26s : ÚNICO en X (base alterna degenerada con: %s)\n", "Unicidad del óptimo", join(diag.bases_alternativas_degeneradas, ", "))
    else
        @printf("  %-26s : SOLUCIÓN ÓPTIMA ÚNICA\n", "Unicidad del óptimo")
    end

    println("\n" * "-"^ancho)
    println(" 1) VARIABLES DE DECISIÓN Y ANÁLISIS DE COSTOS REDUCIDOS")
    println("-"^ancho)
    @printf("  %-12s | %10s | %10s | %12s | %-10s | %14s\n",
            "Variable", "Valor (x)", "Coef. (c)", "Contrib.", "Estado", "Costo Reduc.")
    println("  " * "-"^(ancho - 2))

    set_base = Set(base)
    contrib_total = 0.0
    for j in eachindex(x)
        contrib = c[j] * x[j]
        contrib_total += contrib
        est_var = (j in set_base) ? "Básica" : "No básica"
        @printf("  %-12s | %10.4f | %10.3f | %12.4f | %-10s | %14.4f\n",
                nombres_vars[j], x[j], c[j], contrib, est_var, costos_reducidos[j])
    end
    println("  " * "-"^(ancho - 2))
    @printf("  %-12s | %10s | %10s | %12.4f |\n", "TOTAL Z", "", "", contrib_total)

    if objetivo == :min
        println("  Nota (MIN): El costo reducido >= 0 indica cuánto empeora Z por unidad de esa")
        println("              variable no básica (o cuánto debe bajar su costo para entrar).")
    else
        println("  Nota (MAX): El costo reducido <= 0 indica cuánto empeora Z por unidad de esa")
        println("              variable no básica (o cuánto debe subir su coef. para entrar).")
    end

    println("\n" * "-"^ancho)
    println(" 2) VERIFICACIÓN DE RESTRICCIONES (HOLGURAS, EXCESOS Y PRECIOS SOMBRA)")
    println("-"^ancho)
    @printf("  %-14s | %10s | %-3s | %10s | %12s | %-12s | %11s\n",
            "Restricción", "LHS (A·x)", "Op", "RHS (b)", "Holg./Exc.", "Estado", "P. Sombra")
    println("  " * "-"^(ancho - 2))

    num_restricciones = size(A, 1)
    for i in 1:num_restricciones
        lhs = dot(A[i, :], x)
        lhs = abs(lhs) < 1e-7 ? 0.0 : lhs
        rhs = abs(b[i]) < 1e-7 ? 0.0 : b[i]
        op = operadores[i]
        holg = holguras[i]

        cumple = if op == "<="
            lhs <= rhs + 1e-5
        elseif op == ">="
            lhs >= rhs - 1e-5
        else
            abs(lhs - rhs) <= 1e-5
        end

        est_rest = if !cumple
            "Incumplida"
        elseif abs(holg) < 1e-6
            "Activa"
        elseif op == "<="
            "Con holgura"
        else
            "Con exceso"
        end

        ps_str = isnan(precios_sombra[i]) ? "Dependiente" : @sprintf("%11.4f", precios_sombra[i])
        @printf("  %-14s | %10.4f | %-3s | %10.4f | %12.4f | %-12s | %11s\n",
                nombres_restricciones[i], lhs, op, rhs, holg, est_rest, ps_str)
    end

    if any(isnan, precios_sombra)
        println("  Nota: 'Dependiente' aparece cuando el modelo tiene restricciones redundantes")
        println("        (por ejemplo, las ecuaciones de conservación de flujo en un grafo).")
    end
    println("="^ancho)
end

# ==============================================================================
# 1. MOTOR ALGEBRAICO (Pivoteo y visualización de iteraciones)
# ==============================================================================

"""
Imprime el tableau con formato en cada iteración.
"""
function imprimir_tableau(tableau, iteracion, headers; base=nothing)
    filas, cols = size(tableau)

    variables_basicas = String[]
    if !isnothing(base) && length(base) == filas - 1
        for col_b in base
            if 1 <= col_b <= cols - 1
                push!(variables_basicas, headers[col_b])
            else
                push!(variables_basicas, "---")
            end
        end
    else
        for i in 1:(filas-1)
            var_base = "---"
            for j in 1:(cols-1)
                columna = tableau[:, j]
                if abs(columna[i] - 1.0) < 1e-7
                    otros_ceros = true
                    for k in 1:filas
                        if k != i && abs(columna[k]) > 1e-7
                            otros_ceros = false
                            break
                        end
                    end
                    if otros_ceros
                        var_base = headers[j]
                        break
                    end
                end
            end
            push!(variables_basicas, var_base)
        end
    end
    push!(variables_basicas, "Z")

    ancho_col = max(9, maximum(length.(headers)) + 2)
    ancho_base = max(8, maximum(length.(variables_basicas)) + 1)
    ancho_total = ancho_base + 3 + ancho_col * cols

    println("\n" * "="^ancho_total)
    println(" ITERACIÓN $iteracion")
    println("="^ancho_total)

    print(rpad("Base", ancho_base), " | ")
    for h in headers
        print(lpad(h, ancho_col))
    end
    println()
    println("-"^ancho_total)

    for i in 1:filas
        print(rpad(variables_basicas[i], ancho_base), " | ")
        for j in 1:cols
            val = abs(tableau[i, j]) < 1e-9 ? 0.0 : tableau[i, j]
            print(lpad(@sprintf("%.3f", val), ancho_col))
        end
        println()
        if i == filas - 1
            println("-"^ancho_total)
        end
    end
    println("="^ancho_total)
end

"""
Motor principal del Simplex. Realiza el pivoteo paso a paso.
"""
function motor_simplex_paso_a_paso!(
    tableau,
    encabezados;
    objetivo=:max,
    cols_artificiales=Int[],
    num_vars=0,
    base=nothing,
    verbose_resultado=true,
    mostrar_tablas=true,
    regla_bland=false,
    max_iter=500
)
    filas, cols = size(tableau)
    iter = 0
    base_actual = isnothing(base) ? fill(0, filas - 1) : copy(base)
    usar_base = !isnothing(base)

    if mostrar_tablas
        imprimir_tableau(tableau, iter, encabezados; base=(usar_base ? base_actual : nothing))
    end

    while iter < max_iter
        fila_Z = tableau[end, 1:end-1]

        if all(x -> x >= -1e-7, fila_Z)
            es_infactible = false
            if usar_base
                for (fila_base, col_base) in enumerate(base_actual)
                    if (col_base in cols_artificiales) && tableau[fila_base, end] > 1e-7
                        es_infactible = true
                        break
                    end
                end
            else
                for col in cols_artificiales
                    columna = tableau[1:end-1, col]
                    if count(x -> abs(x) < 1e-7, columna) == length(columna) - 1 &&
                       count(x -> abs(x - 1.0) < 1e-7, columna) == 1
                        fila_base = findfirst(x -> abs(x - 1.0) < 1e-7, columna)
                        if tableau[fila_base, end] > 1e-7
                            es_infactible = true
                            break
                        end
                    end
                end
            end

            if es_infactible
                if verbose_resultado
                    println("\n❌ EL PROBLEMA ES INFACTIBLE.")
                    println("Las restricciones se contradicen. Las variables artificiales no pudieron salir de la base.")
                end
                return (
                    tableau=tableau,
                    base=base_actual,
                    encabezados=encabezados,
                    x=Float64[],
                    z=NaN,
                    estado=:infactible,
                    iteraciones=iter
                )
            else
                valor_final = objetivo == :min ? -tableau[end, end] : tableau[end, end]
                valor_final = abs(valor_final) < 1e-7 ? 0.0 : valor_final
                x_sol = num_vars > 0 ? extraer_solucion(tableau, num_vars; base=(usar_base ? base_actual : nothing)) : Float64[]

                if verbose_resultado
                    println("\n✅ ¡Solución óptima alcanzada en $iter iteraciones!")
                    @printf("Valor final de Z = %.4f\n", valor_final)
                    if num_vars > 0
                        println("Solución de las variables:")
                        for j in 1:num_vars
                            @printf("  %-10s = %8.4f\n", encabezados[j], x_sol[j])
                        end
                    end
                end
                return (
                    tableau=tableau,
                    base=base_actual,
                    encabezados=encabezados,
                    x=x_sol,
                    z=valor_final,
                    estado=:optimo,
                    iteraciones=iter
                )
            end
        end

        col_pivote = regla_bland ? findfirst(x -> x < -1e-7, fila_Z) : argmin(fila_Z)

        min_cociente = Inf
        fila_pivote = -1

        for i in 1:(filas-1)
            if tableau[i, col_pivote] > 1e-7
                cociente = tableau[i, end] / tableau[i, col_pivote]
                if cociente < min_cociente - 1e-9
                    min_cociente = cociente
                    fila_pivote = i
                elseif abs(cociente - min_cociente) <= 1e-9 && regla_bland && usar_base
                    if base_actual[i] < base_actual[fila_pivote]
                        fila_pivote = i
                    end
                end
            end
        end

        if fila_pivote == -1
            if verbose_resultado
                println("\n❌ El problema tiene solución no acotada (infinita).")
            end
            return (
                tableau=tableau,
                base=base_actual,
                encabezados=encabezados,
                x=Float64[],
                z=NaN,
                estado=:no_acotado,
                iteraciones=iter
            )
        end

        if mostrar_tablas
            var_entra = encabezados[col_pivote]
            var_sale = usar_base ? encabezados[base_actual[fila_pivote]] : "Fila $fila_pivote"
            @printf("\n-> Entra: %s (col %d) | Sale: %s (fila %d) | Pivote: %.3f | Cociente mín: %.3f\n",
                    var_entra, col_pivote, var_sale, fila_pivote, tableau[fila_pivote, col_pivote], min_cociente)
        end

        pivote = tableau[fila_pivote, col_pivote]
        tableau[fila_pivote, :] ./= pivote

        for i in 1:filas
            if i != fila_pivote
                factor = tableau[i, col_pivote]
                if abs(factor) > 1e-12
                    tableau[i, :] .-= factor .* tableau[fila_pivote, :]
                end
            end
        end

        if usar_base
            base_actual[fila_pivote] = col_pivote
        end

        iter += 1
        if mostrar_tablas
            imprimir_tableau(tableau, iter, encabezados; base=(usar_base ? base_actual : nothing))
        end
    end

    if verbose_resultado
        println("\n⚠️ Se alcanzó el límite máximo de iteraciones ($max_iter). Intenta activar `regla_bland=true`.")
    end
    return (
        tableau=tableau,
        base=base_actual,
        encabezados=encabezados,
        x=Float64[],
        z=NaN,
        estado=:max_iter,
        iteraciones=iter
    )
end

# ==============================================================================
# 2. MÉTODOS ESPECÍFICOS DE PROGRAMACIÓN LINEAL
# ==============================================================================

"""
Método Simplex Estándar (Todas las restricciones <= con b >= 0)
"""
function preparar_simplex(c, A, b; objetivo=:max, nombres_vars=nothing)
    num_restricciones, num_vars = size(A)
    nombres = obtener_nombres_vars(num_vars, nombres_vars)

    filas = num_restricciones + 1
    cols = num_vars + num_restricciones + 1

    tableau = zeros(Float64, filas, cols)
    tableau[1:num_restricciones, 1:num_vars] = A
    tableau[1:num_restricciones, num_vars+1:end-1] = I(num_restricciones)
    tableau[1:num_restricciones, end] = b

    tableau[end, 1:num_vars] = objetivo == :max ? -c : c

    encabezados = String[]
    append!(encabezados, nombres)
    append!(encabezados, ["S$i" for i in 1:num_restricciones])
    push!(encabezados, "RHS")

    base = collect((num_vars + 1):(num_vars + num_restricciones))

    return tableau, encabezados, base
end

"""
Prepara el Tableau inicial para el Método de la Gran M leyendo los operadores.
"""
function preparar_gran_m(c, A, b, operadores; objetivo=:max, M=100000.0, nombres_vars=nothing)
    num_restricciones, num_vars = size(A)
    nombres = obtener_nombres_vars(num_vars, nombres_vars)

    num_S = count(x -> x == "<=" || x == ">=", operadores)
    num_A = count(x -> x == ">=" || x == "=" || x == "==", operadores)

    filas = num_restricciones + 1
    cols = num_vars + num_S + num_A + 1

    tableau = zeros(Float64, filas, cols)
    tableau[1:num_restricciones, 1:num_vars] = A
    tableau[1:num_restricciones, end] = b

    idx_S = 1
    idx_A = 1
    filas_con_artificiales = Int[]
    base = zeros(Int, num_restricciones)

    for i in 1:num_restricciones
        if operadores[i] == "<="
            col_S = num_vars + idx_S
            tableau[i, col_S] = 1.0
            base[i] = col_S
            idx_S += 1
        elseif operadores[i] == ">="
            col_S = num_vars + idx_S
            col_A = num_vars + num_S + idx_A
            tableau[i, col_S] = -1.0
            tableau[i, col_A] = 1.0
            base[i] = col_A
            push!(filas_con_artificiales, i)
            idx_S += 1
            idx_A += 1
        elseif operadores[i] == "=" || operadores[i] == "=="
            col_A = num_vars + num_S + idx_A
            tableau[i, col_A] = 1.0
            base[i] = col_A
            push!(filas_con_artificiales, i)
            idx_A += 1
        else
            error("Operador no reconocido en restricción $i: $(operadores[i])")
        end
    end

    tableau[end, 1:num_vars] = objetivo == :max ? -c : c
    if num_A > 0
        tableau[end, num_vars + num_S + 1 : end - 1] .= M
    end

    for i in filas_con_artificiales
        tableau[end, :] .-= M .* tableau[i, :]
    end

    encabezados = String[]
    append!(encabezados, nombres)
    append!(encabezados, ["S$i" for i in 1:num_S])
    append!(encabezados, ["A$i" for i in 1:num_A])
    push!(encabezados, "RHS")

    return tableau, encabezados, base
end

"""
Resuelve mediante el Método de Dos Fases, manejando variables artificiales
degeneradas en cero y eliminando filas redundantes antes de Fase 2.
"""
function resolver_dos_fases(
    c,
    A,
    b,
    operadores;
    objetivo=:max,
    nombres_vars=nothing,
    mostrar_tablas=true,
    verbose_resultado=false,
    regla_bland=false,
    max_iter=500
)
    num_restricciones, num_vars = size(A)
    nombres = obtener_nombres_vars(num_vars, nombres_vars)
    num_S = count(x -> x == "<=" || x == ">=", operadores)
    num_A = count(x -> x == ">=" || x == "=" || x == "==", operadores)

    if num_A == 0
        println("\nℹ️ No hay variables artificiales. Pasando a Simplex normal...")
        tableau, encabezados, base = preparar_simplex(c, A, b; objetivo=objetivo, nombres_vars=nombres)
        res = motor_simplex_paso_a_paso!(
            tableau, encabezados;
            objetivo=objetivo, num_vars=num_vars, base=base,
            verbose_resultado=verbose_resultado, mostrar_tablas=mostrar_tablas,
            regla_bland=regla_bland, max_iter=max_iter
        )
        return merge(res, (iter_fase1=0, iter_fase2=res.iteraciones))
    end

    println("\n" * "="^55)
    println(" 🟡 INICIANDO FASE 1 (Minimizar Artificiales)")
    println("="^55)

    filas = num_restricciones + 1
    cols = num_vars + num_S + num_A + 1
    tableau = zeros(Float64, filas, cols)

    tableau[1:num_restricciones, 1:num_vars] = A
    tableau[1:num_restricciones, end] = b

    idx_S = 1
    idx_A = 1
    filas_con_artificiales = Int[]
    base = zeros(Int, num_restricciones)

    for i in 1:num_restricciones
        if operadores[i] == "<="
            col_S = num_vars + idx_S
            tableau[i, col_S] = 1.0
            base[i] = col_S
            idx_S += 1
        elseif operadores[i] == ">="
            col_S = num_vars + idx_S
            col_A = num_vars + num_S + idx_A
            tableau[i, col_S] = -1.0
            tableau[i, col_A] = 1.0
            base[i] = col_A
            push!(filas_con_artificiales, i)
            idx_S += 1
            idx_A += 1
        elseif operadores[i] == "=" || operadores[i] == "=="
            col_A = num_vars + num_S + idx_A
            tableau[i, col_A] = 1.0
            base[i] = col_A
            push!(filas_con_artificiales, i)
            idx_A += 1
        else
            error("Operador no reconocido en restricción $i: $(operadores[i])")
        end
    end

    tableau[end, num_vars + num_S + 1 : end - 1] .= 1.0
    for i in filas_con_artificiales
        tableau[end, :] .-= tableau[i, :]
    end

    encabezados = String[]
    append!(encabezados, nombres)
    append!(encabezados, ["S$i" for i in 1:num_S])
    append!(encabezados, ["A$i" for i in 1:num_A])
    push!(encabezados, "RHS")

    cols_A = collect((num_vars + num_S + 1):(num_vars + num_S + num_A))
    res_f1 = motor_simplex_paso_a_paso!(
        tableau, encabezados;
        objetivo=:max, cols_artificiales=cols_A, num_vars=0, base=base,
        verbose_resultado=false, mostrar_tablas=mostrar_tablas,
        regla_bland=regla_bland, max_iter=max_iter
    )

    if res_f1.estado != :optimo || abs(res_f1.tableau[end, end]) > 1e-5
        println("\n❌ FIN DE FASE 1: Z no es cero (Valor = $(round(res_f1.tableau[end, end], digits=4))).")
        println("EL PROBLEMA ORIGINAL ES INFACTIBLE.")
        return (
            tableau=res_f1.tableau,
            base=res_f1.base,
            encabezados=encabezados,
            x=Float64[],
            z=NaN,
            estado=:infactible,
            iteraciones=res_f1.iteraciones,
            iter_fase1=res_f1.iteraciones,
            iter_fase2=0
        )
    end

    tableau = res_f1.tableau
    base_f1 = res_f1.base

    for fila_base in eachindex(base_f1)
        if (base_f1[fila_base] in cols_A) && abs(tableau[fila_base, end]) < 1e-7
            for k in 1:(num_vars + num_S)
                if abs(tableau[fila_base, k]) > 1e-7
                    pivote = tableau[fila_base, k]
                    tableau[fila_base, :] ./= pivote
                    for i in axes(tableau, 1)
                        if i != fila_base
                            factor = tableau[i, k]
                            if abs(factor) > 1e-12
                                tableau[i, :] .-= factor .* tableau[fila_base, :]
                            end
                        end
                    end
                    base_f1[fila_base] = k
                    break
                end
            end
        end
    end

    cols_a_mantener = vcat(1:(num_vars + num_S), [cols])
    tableau_fase2 = tableau[:, cols_a_mantener]
    encabezados_fase2 = encabezados[cols_a_mantener]

    filas_validas = Int[]
    base_f2 = Int[]
    num_redundantes = 0
    for i in 1:num_restricciones
        if !(base_f1[i] in cols_A) && any(x -> abs(x) > 1e-7, tableau_fase2[i, :])
            push!(filas_validas, i)
            push!(base_f2, base_f1[i])
        else
            num_redundantes += 1
        end
    end
    push!(filas_validas, num_restricciones + 1)
    tableau_fase2 = tableau_fase2[filas_validas, :]

    println("\n✅ FASE 1 COMPLETADA EN $(res_f1.iteraciones) ITERACIONES.")
    if num_redundantes > 0
        println("ℹ️ Se eliminó $num_redundantes restricción(es) linealmente dependiente(s) antes de Fase 2.")
    end
    println("\n" * "="^55)
    println(" 🟢 INICIANDO FASE 2 (Optimizar función original)")
    println("="^55)

    tableau_fase2[end, :] .= 0.0
    tableau_fase2[end, 1:num_vars] = objetivo == :max ? -c : c

    for (fila_base, col_base) in enumerate(base_f2)
        factor = tableau_fase2[end, col_base]
        if abs(factor) > 1e-7
            tableau_fase2[end, :] .-= factor .* tableau_fase2[fila_base, :]
        end
    end

    res_f2 = motor_simplex_paso_a_paso!(
        tableau_fase2, encabezados_fase2;
        objetivo=objetivo, num_vars=num_vars, base=base_f2,
        verbose_resultado=verbose_resultado, mostrar_tablas=mostrar_tablas,
        regla_bland=regla_bland, max_iter=max_iter
    )

    return (
        tableau=res_f2.tableau,
        base=res_f2.base,
        encabezados=res_f2.encabezados,
        x=res_f2.x,
        z=res_f2.z,
        estado=res_f2.estado,
        iteraciones=res_f1.iteraciones + res_f2.iteraciones,
        iter_fase1=res_f1.iteraciones,
        iter_fase2=res_f2.iteraciones
    )
end

# ==============================================================================
# 3. INTERFAZ PRINCIPAL DE PROGRAMACIÓN LINEAL (CUALQUIER MODELO PL)
# ==============================================================================

"""
Función principal para resolver cualquier modelo de Programación Lineal.
- `metodo`: :simplex, :gran_m, :dos_fases
- `c`: Vector de coeficientes de función objetivo
- `A`: Matriz de coeficientes de restricciones
- `b`: Vector del lado derecho (valores negativos se normalizan automáticamente)
- `operadores`: Vector de operadores ("<=", ">=", "=")
- `objetivo`: :max o :min
- `M_penalizacion`: valor de M para Gran M (por defecto se escala automáticamente si es `nothing`)
"""
function resolver_pl(
    metodo::Symbol,
    c,
    A,
    b,
    operadores=["<=" for _ in 1:length(b)];
    objetivo=:max,
    M_penalizacion=nothing,
    nombres_vars=nothing,
    nombres_restricciones=nothing,
    mostrar_tablas=true,
    mostrar_reporte=true,
    regla_bland=false,
    max_iter=500
)
    t_inicio = time_ns()

    println("\n" * "="^60)
    println(" INICIANDO RESOLVEDOR: $(uppercase(string(metodo))) | Objetivo: $(uppercase(string(objetivo)))")
    println("="^60)

    c_vec = Float64.(c)
    A_orig = Float64.(A)
    b_orig = Float64.(b)
    ops_orig = String.(operadores)

    M_efectiva = if isnothing(M_penalizacion)
        max(100000.0, 1000.0 * max(1.0, maximum(abs, c_vec)))
    else
        Float64(M_penalizacion)
    end

    A_norm, b_norm, ops_norm, signos_norm = normalizar_restricciones(A_orig, b_orig, ops_orig)

    num_restricciones, num_vars = size(A_norm)
    nombres = obtener_nombres_vars(num_vars, nombres_vars)
    nom_rest = obtener_nombres_restricciones(num_restricciones, nombres_restricciones)

    num_S = count(x -> x == "<=" || x == ">=", ops_norm)
    num_A = count(x -> x == ">=" || x == "=" || x == "==", ops_norm)
    cols_A = num_A > 0 ? collect((num_vars + num_S + 1):(num_vars + num_S + num_A)) : Int[]

    metodo_efectivo = metodo
    cols_art_final = Int[]

    if metodo == :simplex
        if any(op -> op == ">=" || op == "=" || op == "==", ops_norm)
            println("\n⚠️ Se detectaron operadores >= o =. Redirigiendo automáticamente a Gran M (M = $(round(M_efectiva, digits=1)))...\n")
            metodo_efectivo = :gran_m
            cols_art_final = cols_A
            tableau, encabezados, base = preparar_gran_m(
                c_vec, A_norm, b_norm, ops_norm;
                objetivo=objetivo, M=M_efectiva, nombres_vars=nombres
            )
            res = motor_simplex_paso_a_paso!(
                tableau, encabezados;
                objetivo=objetivo, cols_artificiales=cols_A, num_vars=num_vars, base=base,
                verbose_resultado=!mostrar_reporte, mostrar_tablas=mostrar_tablas,
                regla_bland=regla_bland, max_iter=max_iter
            )
            iter_f1, iter_f2 = 0, res.iteraciones
        else
            tableau, encabezados, base = preparar_simplex(
                c_vec, A_norm, b_norm;
                objetivo=objetivo, nombres_vars=nombres
            )
            res = motor_simplex_paso_a_paso!(
                tableau, encabezados;
                objetivo=objetivo, num_vars=num_vars, base=base,
                verbose_resultado=!mostrar_reporte, mostrar_tablas=mostrar_tablas,
                regla_bland=regla_bland, max_iter=max_iter
            )
            iter_f1, iter_f2 = 0, res.iteraciones
        end

    elseif metodo == :gran_m
        cols_art_final = cols_A
        tableau, encabezados, base = preparar_gran_m(
            c_vec, A_norm, b_norm, ops_norm;
            objetivo=objetivo, M=M_efectiva, nombres_vars=nombres
        )
        res = motor_simplex_paso_a_paso!(
            tableau, encabezados;
            objetivo=objetivo, cols_artificiales=cols_A, num_vars=num_vars, base=base,
            verbose_resultado=!mostrar_reporte, mostrar_tablas=mostrar_tablas,
            regla_bland=regla_bland, max_iter=max_iter
        )
        iter_f1, iter_f2 = 0, res.iteraciones

    elseif metodo == :dos_fases
        res = resolver_dos_fases(
            c_vec, A_norm, b_norm, ops_norm;
            objetivo=objetivo, nombres_vars=nombres,
            mostrar_tablas=mostrar_tablas, verbose_resultado=!mostrar_reporte,
            regla_bland=regla_bland, max_iter=max_iter
        )
        iter_f1, iter_f2 = res.iter_fase1, res.iter_fase2
    else
        error("Método no reconocido: $metodo. Usa :simplex, :gran_m o :dos_fases")
    end

    tiempo_ms = (time_ns() - t_inicio) / 1e6

    if res.estado != :optimo
        if mostrar_reporte
            println("\n⚠️ Estado final: $(uppercase(string(res.estado))) | Iteraciones: $(res.iteraciones) | Tiempo: $(round(tiempo_ms, digits=2)) ms")
        end
        return (
            tableau=res.tableau,
            base=res.base,
            encabezados=res.encabezados,
            x=res.x,
            z=res.z,
            estado=res.estado,
            iteraciones=res.iteraciones,
            iter_fase1=iter_f1,
            iter_fase2=iter_f2,
            tiempo_ms=tiempo_ms,
            costos_reducidos=Float64[],
            holguras=Float64[],
            precios_sombra=Float64[],
            degenerada=false,
            vars_degeneradas=String[],
            optimos_alternativos=String[],
            bases_alternativas_degeneradas=String[]
        )
    end

    costos_reducidos = [
        let v = (objetivo == :min ? res.tableau[end, j] : -res.tableau[end, j])
            abs(v) < 1e-7 ? 0.0 : v
        end
        for j in 1:num_vars
    ]

    holguras = [
        let diff = abs(b_orig[i] - dot(A_orig[i, :], res.x))
            diff < 1e-7 ? 0.0 : diff
        end
        for i in 1:num_restricciones
    ]

    precios_sombra = calcular_precios_sombra(
        c_vec, A_norm, ops_norm, signos_norm, res.base; objetivo=objetivo
    )

    diag = diagnosticar_optimo(
        res.tableau, res.base, res.encabezados, num_vars; cols_artificiales=cols_art_final
    )

    if mostrar_reporte
        imprimir_reporte_detallado(
            metodo=metodo_efectivo,
            objetivo=objetivo,
            estado=res.estado,
            z=res.z,
            x=res.x,
            c=c_vec,
            A=A_orig,
            b=b_orig,
            operadores=ops_orig,
            nombres_vars=nombres,
            nombres_restricciones=nom_rest,
            base=res.base,
            encabezados=res.encabezados,
            costos_reducidos=costos_reducidos,
            holguras=holguras,
            precios_sombra=precios_sombra,
            iteraciones=res.iteraciones,
            iter_fase1=iter_f1,
            iter_fase2=iter_f2,
            tiempo_ms=tiempo_ms,
            diag=diag
        )
    end

    return (
        tableau=res.tableau,
        base=res.base,
        encabezados=res.encabezados,
        x=res.x,
        z=res.z,
        estado=res.estado,
        iteraciones=res.iteraciones,
        iter_fase1=iter_f1,
        iter_fase2=iter_f2,
        tiempo_ms=tiempo_ms,
        costos_reducidos=costos_reducidos,
        holguras=holguras,
        precios_sombra=precios_sombra,
        degenerada=diag.degenerada,
        vars_degeneradas=diag.vars_degeneradas,
        optimos_alternativos=diag.optimos_alternativos,
        bases_alternativas_degeneradas=diag.bases_alternativas_degeneradas
    )
end

# ==============================================================================
# 4. MOTOR GENÉRICO DE GRAFOS -> PROGRAMACIÓN LINEAL (DIRIGIDOS, NO DIRIGIDOS Y MIXTOS)
# ==============================================================================

"""
Representa un arco dirigido (una variable de decisión x_{origen, destino} en PL).
"""
struct ArcoPL
    origen::Any
    destino::Any
    peso::Float64
end

"""
Estructura genérica de grafo para resolver rutas óptimas mediante PL.
- `nodos`: Vector de nodos (acepta números como 1, 2... o texto/símbolos como "A", "CDMX", :Inicio).
- `arcos`: Lista expandida de arcos dirigidos (cada arista no dirigida se expande en dos arcos opuestos).
- `dirigido_defecto`: `true` si las conexiones de 3 elementos `(u, v, peso)` son dirigidas por defecto; `false` si son no dirigidas.
- `aristas_no_dirigidas`: Conjunto de pares `(u, v)` creados como aristas no dirigidas (para reportes y gráfica limpia).
"""
mutable struct GrafoPL
    nodos::Vector{Any}
    arcos::Vector{ArcoPL}
    dirigido_defecto::Bool
    aristas_no_dirigidas::Set{Tuple{Any, Any}}
end

"""
Crea un grafo vacío o con una lista inicial de nodos.
- `dirigido=true` para grafo dirigido por defecto.
- `dirigido=false` para grafo no dirigido por defecto.
"""
function crear_grafo(nodos=Any[]; dirigido::Bool=true)
    lista_nodos = Any[]
    for n in nodos
        if !(n in lista_nodos)
            push!(lista_nodos, n)
        end
    end
    return GrafoPL(lista_nodos, ArcoPL[], dirigido, Set{Tuple{Any, Any}}())
end

"""
Agrega un nodo al grafo si aún no existe.
"""
function agregar_nodo!(g::GrafoPL, nodo)
    if !(nodo in g.nodos)
        push!(g.nodos, nodo)
    end
    return g
end

"""
Agrega una relación DIRIGIDA `u -> v` con peso `peso`.
Si el arco `(u, v)` ya existía, actualiza su peso mostrando un aviso.
"""
function agregar_arco!(g::GrafoPL, u, v, peso::Real)
    agregar_nodo!(g, u)
    agregar_nodo!(g, v)
    w = Float64(peso)
    if u == v
        @warn "Se detectó un lazo sobre el mismo nodo ($u -> $v); normalmente no aporta a una ruta simple."
    end
    if w < 0
        @warn "El arco ($u -> $v) tiene peso negativo ($w). Si existen ciclos negativos, el modelo PL será no acotado."
    end
    idx_existente = findfirst(a -> a.origen == u && a.destino == v, g.arcos)
    if !isnothing(idx_existente)
        @warn "El arco dirigido ($u -> $v) ya existía con peso $(g.arcos[idx_existente].peso). Se actualizará a $w."
        g.arcos[idx_existente] = ArcoPL(u, v, w)
    else
        push!(g.arcos, ArcoPL(u, v, w))
    end
    return g
end

"""
Agrega una relación NO DIRIGIDA entre `u` y `v` con el mismo `peso` en ambos sentidos.
Internamente genera dos variables de flujo: `u -> v` y `v -> u`.
"""
function agregar_arista!(g::GrafoPL, u, v, peso::Real)
    if peso < 0
        @warn "La arista no dirigida ($u <-> $v) tiene peso negativo ($peso). En PL generará un ciclo negativo y solución no acotada."
    end
    agregar_arco!(g, u, v, peso)
    if u != v
        agregar_arco!(g, v, u, peso)
        push!(g.aristas_no_dirigidas, (u, v))
        push!(g.aristas_no_dirigidas, (v, u))
    end
    return g
end

"""
Agrega una relación BIDIRECCIONAL con pesos independientes para cada sentido:
`u -> v` con `peso_ida` y `v -> u` con `peso_vuelta`.
"""
function agregar_arista!(g::GrafoPL, u, v, peso_ida::Real, peso_vuelta::Real)
    agregar_arco!(g, u, v, peso_ida)
    agregar_arco!(g, v, u, peso_vuelta)
    return g
end

"""
Agrega una conexión al grafo aceptando múltiples formatos de tupla:
- `(u, v, peso)` -> usa `g.dirigido_defecto` (`true` = dirigido, `false` = no dirigido).
- `(u, v, peso, true)` o `(u, v, peso, :dirigido)` -> arco dirigido `u -> v`.
- `(u, v, peso, false)` o `(u, v, peso, :no_dirigido)` -> arista no dirigida `u <-> v` (mismo peso).
- `(u, v, peso_ida, peso_vuelta)` -> bidireccional con distinto peso en cada dirección.
"""
function agregar_conexion!(g::GrafoPL, conexion::Tuple)
    n = length(conexion)
    if n == 3
        u, v, peso = conexion
        if g.dirigido_defecto
            agregar_arco!(g, u, v, peso)
        else
            agregar_arista!(g, u, v, peso)
        end
    elseif n == 4
        u, v, p1, p2 = conexion
        if p2 isa Bool
            if p2
                agregar_arco!(g, u, v, p1)
            else
                agregar_arista!(g, u, v, p1)
            end
        elseif p2 isa Symbol
            if p2 in (:dirigido, :d, :dir)
                agregar_arco!(g, u, v, p1)
            elseif p2 in (:no_dirigido, :nd, :bidireccional, :undirected)
                agregar_arista!(g, u, v, p1)
            else
                error("Tipo de conexión no reconocido: $p2. Usa :dirigido o :no_dirigido (o true/false).")
            end
        elseif p2 isa Real
            agregar_arista!(g, u, v, p1, p2)
        else
            error("El 4to elemento de la conexión $conexion debe ser Bool, Symbol (:dirigido/:no_dirigido) o Real (peso_vuelta).")
        end
    else
        error("Formato de conexión inválido: $conexion. Usa (u, v, peso), (u, v, peso, true/false) o (u, v, peso_ida, peso_vuelta).")
    end
    return g
end

"""
Construye un `GrafoPL` a partir de una lista de `nodos` y una lista de `conexiones`.
"""
function construir_grafo(nodos, conexiones; dirigido::Bool=true)
    g = crear_grafo(nodos; dirigido=dirigido)
    for c in conexiones
        agregar_conexion!(g, c)
    end
    return g
end

"""
Construye un `GrafoPL` infiriendo automáticamente los nodos desde `conexiones`.
"""
function construir_grafo(conexiones; dirigido::Bool=true)
    return construir_grafo(Any[], conexiones; dirigido=dirigido)
end

"""
Genera nombres legibles y únicos para las variables de cada arco del grafo.
Usa `x12` / `xAB` si todas las etiquetas tienen 1 carácter; en caso contrario usa `x_1_10` / `x_A_B`.
"""
function generar_nombres_arcos(g::GrafoPL)
    cortos = ["x$(a.origen)$(a.destino)" for a in g.arcos]
    etiquetas_cortas = all(n -> length(string(n)) == 1, g.nodos)
    if etiquetas_cortas && length(unique(cortos)) == length(cortos)
        return cortos
    end
    return ["x_$(a.origen)_$(a.destino)" for a in g.arcos]
end

"""
Convierte cualquier `GrafoPL` en su modelo de Programación Lineal estándar:
`c` (pesos), `A` (matriz de incidencia de conservación de flujo), `b` (oferta/demanda),
`operadores` ("="), `nombres_vars` y `nombres_restricciones`.
"""
function grafo_a_pl(g::GrafoPL, origen, destino)
    if !(origen in g.nodos)
        error("El nodo origen '$origen' no existe en el grafo. Nodos disponibles: $(g.nodos)")
    end
    if !(destino in g.nodos)
        error("El nodo destino '$destino' no existe en el grafo. Nodos disponibles: $(g.nodos)")
    end
    if origen == destino
        error("El nodo origen y el nodo destino deben ser diferentes (ambos son '$origen').")
    end
    if isempty(g.arcos)
        error("El grafo no tiene conexiones/arcos definidos.")
    end

    num_nodos = length(g.nodos)
    num_arcos = length(g.arcos)
    idx_nodo = Dict(n => i for (i, n) in enumerate(g.nodos))

    c = [a.peso for a in g.arcos]
    A = zeros(Float64, num_nodos, num_arcos)
    for (j, arco) in enumerate(g.arcos)
        A[idx_nodo[arco.origen], j] += 1.0   # Salida del nodo origen del arco
        A[idx_nodo[arco.destino], j] -= 1.0  # Entrada al nodo destino del arco
    end

    b = zeros(Float64, num_nodos)
    b[idx_nodo[origen]] = 1.0
    b[idx_nodo[destino]] = -1.0

    operadores = fill("=", num_nodos)
    nombres_vars = generar_nombres_arcos(g)
    nombres_restricciones = ["Nodo $(n)" for n in g.nodos]

    return (
        c=c,
        A=A,
        b=b,
        operadores=operadores,
        nombres_vars=nombres_vars,
        nombres_restricciones=nombres_restricciones
    )
end

"""
Imprime el planteamiento matemático del modelo de PL generado a partir del grafo.
"""
function imprimir_planteamiento_grafo(g::GrafoPL, origen, destino, nombres_vars; objetivo=:min)
    ancho = 86
    println("\n" * "="^ancho)
    println(" 📝 PLANTEAMIENTO MATEMÁTICO DEL GRAFO (MODELO DE PL)")
    println("="^ancho)

    tipo_grafo = if isempty(g.aristas_no_dirigidas)
        "Dirigido"
    elseif length(g.aristas_no_dirigidas) == length(g.arcos)
        "No dirigido (expandido a arcos bidireccionales para PL)"
    else
        "Mixto (arcos dirigidos + aristas no dirigidas)"
    end
    println("  Tipo de grafo : $tipo_grafo")
    println("  Nodos ($(length(g.nodos)))     : ", join(string.(g.nodos), ", "))
    println("  Variables ($(length(g.arcos))) : ", join(nombres_vars, ", "))

    terminos_z = ["$(round(g.arcos[j].peso, digits=3))·$(nombres_vars[j])" for j in eachindex(g.arcos)]
    obj_str = objetivo == :min ? "Min Z" : "Max Z"
    println("\nFunción objetivo:")
    println("  $obj_str = " * join(terminos_z, " + "))

    println("\nRestricciones de conservación de flujo (Salidas - Entradas = b_i):")
    for nodo in g.nodos
        terminos = String[]
        for (j, arco) in enumerate(g.arcos)
            if arco.origen == nodo && arco.destino == nodo
                continue
            elseif arco.origen == nodo
                push!(terminos, "+ $(nombres_vars[j])")
            elseif arco.destino == nodo
                push!(terminos, "- $(nombres_vars[j])")
            end
        end
        rhs = nodo == origen ? 1 : (nodo == destino ? -1 : 0)
        rol = nodo == origen ? "Origen" : (nodo == destino ? "Destino" : "Transbordo")
        expr = isempty(terminos) ? "0" : join(terminos, " ")
        if startswith(expr, "+ ")
            expr = expr[3:end]
        end
        @printf("  Nodo %-6s (%-10s): %-40s = %2d\n", string(nodo), rol, expr, rhs)
    end
    println("  No negatividad         : x_ij >= 0 para todo arco dirigido (i, j)")
    println("="^ancho)
end

"""
Imprime el reporte completo orientado al grafo:
A) Recorrido óptimo paso a paso con costos acumulados
B) Análisis de todos los arcos (usados vs descartados y sensibilidad por costo reducido)
C) Verificación de balance de flujo en cada nodo
"""
function imprimir_reporte_grafo(g::GrafoPL, origen, destino, nombres_vars, res; objetivo=:min)
    ancho = 86
    titulo_ruta = objetivo == :min ? "RUTA MÁS CORTA" : "RUTA MÁS LARGA"
    println("\n" * "="^ancho)
    println(" 🗺️  REPORTE DETALLADO DEL GRAFO ($titulo_ruta: $origen → $destino)")
    println("="^ancho)

    arcos_activos_idx = [i for i in eachindex(g.arcos) if res.x[i] > 0.5]
    ruta_nodos = Any[origen]
    ruta_arcos_idx = Int[]
    actual = origen
    visitados = Set{Any}([origen])

    while actual != destino
        idx_pos = findfirst(i -> g.arcos[i].origen == actual && !(i in ruta_arcos_idx), arcos_activos_idx)
        isnothing(idx_pos) && break
        arco_idx = arcos_activos_idx[idx_pos]
        siguiente = g.arcos[arco_idx].destino
        push!(ruta_arcos_idx, arco_idx)
        push!(ruta_nodos, siguiente)
        if siguiente in visitados
            break
        end
        push!(visitados, siguiente)
        actual = siguiente
    end

    println(" A) RECORRIDO ÓPTIMO PASO A PASO")
    println("-"^ancho)
    @printf("  %-5s | %-14s | %-10s | %10s | %14s | %11s\n",
            "Paso", "Tramo", "Variable", "Peso", "Acumulado", "% del Total")
    println("  " * "-"^(ancho - 2))

    acum = 0.0
    for (paso, idx) in enumerate(ruta_arcos_idx)
        a = g.arcos[idx]
        acum += a.peso
        pct = abs(res.z) > 1e-9 ? 100.0 * a.peso / res.z : 0.0
        tramo = "$(a.origen) -> $(a.destino)"
        @printf("  %-5d | %-14s | %-10s | %10.2f | %14.2f | %10.1f%%\n",
                paso, tramo, nombres_vars[idx], a.peso, acum, pct)
    end
    println("  " * "-"^(ancho - 2))
    @printf("  Ruta completa : %s\n", join(string.(ruta_nodos), " -> "))
    @printf("  Resumen       : %d de %d arcos dirigidos utilizados | Valor óptimo Z = %.2f\n",
            length(ruta_arcos_idx), length(g.arcos), res.z)

    println("\n" * "-"^ancho)
    println(" B) ANÁLISIS COMPLETO DE RELACIONES DIRIGIDAS (USADAS VS DESCARTADAS)")
    println("-"^ancho)
    @printf("  %-12s | %-8s | %7s | %5s | %-11s | %8s | %-22s\n",
            "Relación", "Var.", "Peso", "x_ij", "Estado", "C. Red.", "Interpretación")
    println("  " * "-"^(ancho - 2))

    set_base = Set(res.base)
    tiene_cr = length(res.costos_reducidos) == length(g.arcos)
    for (idx, a) in enumerate(g.arcos)
        val = res.x[idx]
        cr = tiene_cr ? res.costos_reducidos[idx] : 0.0
        en_ruta = val > 0.5
        en_base = idx in set_base

        estado_str = en_ruta ? "EN RUTA" : (en_base ? "Base (0)" : "Descartado")
        interp = if en_ruta
            "Forma parte de la ruta"
        elseif en_base
            "Básica degenerada (0)"
        elseif abs(cr) < 1e-7
            "Empate / base alterna"
        elseif objetivo == :min
            @sprintf("Debe bajar >= %.2f", cr)
        else
            @sprintf("Debe subir >= %.2f", abs(cr))
        end

        rel_str = "$(a.origen) -> $(a.destino)"
        @printf("  %-12s | %-8s | %7.2f | %5.1f | %-11s | %8.2f | %-22s\n",
                rel_str, nombres_vars[idx], a.peso, val, estado_str, cr, interp)
    end

    println("\n" * "-"^ancho)
    println(" C) VERIFICACIÓN DE CONSERVACIÓN DE FLUJO POR NODO")
    println("-"^ancho)
    @printf("  %-10s | %-11s | %10s | %10s | %12s | %8s | %-8s\n",
            "Nodo", "Rol", "Entradas", "Salidas", "Sal - Ent", "Req. (b)", "Estado")
    println("  " * "-"^(ancho - 2))

    for nodo in g.nodos
        entradas = sum((res.x[i] for (i, a) in enumerate(g.arcos) if a.destino == nodo); init=0.0)
        salidas  = sum((res.x[i] for (i, a) in enumerate(g.arcos) if a.origen == nodo); init=0.0)
        balance = salidas - entradas
        req = nodo == origen ? 1.0 : (nodo == destino ? -1.0 : 0.0)
        rol = nodo == origen ? "Origen" : (nodo == destino ? "Destino" : "Transbordo")
        ok = abs(balance - req) < 1e-5 ? "✔ Cumple" : "✘ Error"

        @printf("  %-10s | %-11s | %10.2f | %10.2f | %12.2f | %8.2f | %-8s\n",
                string(nodo), rol, entradas, salidas, balance, req, ok)
    end
    println("="^ancho)

    return ruta_nodos, ruta_arcos_idx
end

# ------------------------------------------------------------------------------
# UTILIDADES GEOMÉTRICAS Y LAYOUT INTELIGENTE (SIN CRUCES NI EMPALMES)
# ------------------------------------------------------------------------------

"""
Verifica si dos segmentos 2D (p1-p2 y p3-p4) se cruzan propiamente (excluyendo extremos compartidos).
"""
function _segmentos_se_cruzan(p1::Tuple{Float64, Float64}, p2::Tuple{Float64, Float64},
                              p3::Tuple{Float64, Float64}, p4::Tuple{Float64, Float64})
    if p1 == p3 || p1 == p4 || p2 == p3 || p2 == p4
        return false
    end
    ccw(A, B, C) = (C[2] - A[2]) * (B[1] - A[1]) - (B[2] - A[2]) * (C[1] - A[1])
    d1 = ccw(p3, p4, p1)
    d2 = ccw(p3, p4, p2)
    d3 = ccw(p1, p2, p3)
    d4 = ccw(p1, p2, p4)
    return ((d1 > 1e-9 && d2 < -1e-9) || (d1 < -1e-9 && d2 > 1e-9)) &&
           ((d3 > 1e-9 && d4 < -1e-9) || (d3 < -1e-9 && d4 > 1e-9))
end

"""
Genera todas las permutaciones de un vector pequeño (sin dependencias externas).
"""
function _permutaciones(v::Vector{Any})
    n = length(v)
    if n <= 1
        return [copy(v)]
    end
    res = Vector{Vector{Any}}()
    for i in 1:n
        resto = vcat(v[1:i-1], v[i+1:end])
        for p in _permutaciones(resto)
            push!(res, vcat(Any[v[i]], p))
        end
    end
    return res
end

"""
Asigna capas horizontales (0, 1, ..., L-1) por BFS desde `origen`,
colocando siempre `destino` en la capa más a la derecha.
"""
function _asignar_capas_grafo(g::GrafoPL, origen, destino)
    adj_dir = Dict{Any, Vector{Any}}(n => Any[] for n in g.nodos)
    adj_nd  = Dict{Any, Vector{Any}}(n => Any[] for n in g.nodos)
    for a in g.arcos
        a.origen == a.destino && continue
        push!(adj_dir[a.origen], a.destino)
        push!(adj_nd[a.origen], a.destino)
        push!(adj_nd[a.destino], a.origen)
    end

    # BFS dirigido desde origen
    capa = Dict{Any, Int}(origen => 0)
    cola = Any[origen]
    while !isempty(cola)
        u = popfirst!(cola)
        for v in adj_dir[u]
            if !haskey(capa, v)
                capa[v] = capa[u] + 1
                push!(cola, v)
            end
        end
    end

    # Respaldo BFS no dirigido para nodos alcanzables en sentido inverso
    cola_nd = collect(keys(capa))
    while !isempty(cola_nd)
        u = popfirst!(cola_nd)
        for v in adj_nd[u]
            if !haskey(capa, v)
                capa[v] = capa[u] + 1
                push!(cola_nd, v)
            end
        end
    end

    max_capa = isempty(capa) ? 0 : maximum(values(capa))
    desconectados = [n for n in g.nodos if !haskey(capa, n)]

    # Colocar `destino` en la última capa (extremo derecho)
    if haskey(capa, destino)
        misma_capa = count(n -> get(capa, n, -1) == capa[destino], g.nodos)
        if capa[destino] < max_capa || misma_capa > 1
            capa[destino] = max_capa + 1
        end
    else
        capa[destino] = max_capa + 1
        filter!(n -> n != destino, desconectados)
    end

    # Compactar índices de capa a 0, 1, ..., L-1
    capas_usadas = sort(unique(collect(values(capa))))
    mapa_capa = Dict(old => (idx - 1) for (idx, old) in enumerate(capas_usadas))
    for n in keys(capa)
        capa[n] = mapa_capa[capa[n]]
    end

    return capa, desconectados
end

"""
Convierte una agrupación de nodos por capa en coordenadas `(x, y)` centradas.
"""
function _coordenadas_desde_grupos(grupos::Dict{Int, Vector{Any}}, desconectados::Vector{Any};
                                   sep_x::Float64=2.3, sep_y::Float64=1.8)
    coords = Dict{Any, Tuple{Float64, Float64}}()
    for c_idx in sort(collect(keys(grupos)))
        lista = grupos[c_idx]
        m = length(lista)
        x_val = Float64(c_idx) * sep_x
        if m == 1
            coords[lista[1]] = (x_val, 0.0)
        else
            ys = range(sep_y * (m - 1) / 2.0, -sep_y * (m - 1) / 2.0, length=m)
            for (k, n) in enumerate(lista)
                coords[n] = (x_val, Float64(ys[k]))
            end
        end
    end

    if !isempty(desconectados)
        y_min = isempty(coords) ? 0.0 : minimum(p[2] for p in values(coords))
        for (k, n) in enumerate(desconectados)
            coords[n] = (Float64(k - 1) * sep_x, y_min - sep_y)
        end
    end
    return coords
end

"""
Evalúa la calidad visual de un ordenamiento de capas:
penaliza cruces locales, cruces largos, paso sobre nodos intermedios y longitud total.
"""
function _puntuar_layout(grupos::Dict{Int, Vector{Any}}, desconectados::Vector{Any},
                         aristas_unicas::Vector{Tuple{Any, Any}}, capa::Dict{Any, Int};
                         sep_x::Float64=2.3, sep_y::Float64=1.8)
    coords = _coordenadas_desde_grupos(grupos, desconectados; sep_x=sep_x, sep_y=sep_y)
    cruces_locales = 0
    cruces_largos = 0
    golpes_nodo = 0
    longitud_total = 0.0
    penal_interior = 0.0

    n_e = length(aristas_unicas)
    for i in 1:n_e
        u1, v1 = aristas_unicas[i]
        p1, p2 = coords[u1], coords[v1]
        larga1 = abs(get(capa, u1, 0) - get(capa, v1, 0)) >= 2
        dx, dy = p2[1] - p1[1], p2[2] - p1[2]
        l2 = dx * dx + dy * dy
        longitud_total += sqrt(l2)

        if l2 > 1e-9
            for (w, pw) in coords
                (w == u1 || w == v1) && continue
                t = ((pw[1] - p1[1]) * dx + (pw[2] - p1[2]) * dy) / l2
                if 0.05 < t < 0.95
                    px = p1[1] + t * dx
                    py = p1[2] + t * dy
                    if hypot(pw[1] - px, pw[2] - py) < 0.48
                        golpes_nodo += 1
                    end
                end
            end
        end

        for j in (i+1):n_e
            u2, v2 = aristas_unicas[j]
            if _segmentos_se_cruzan(p1, p2, coords[u2], coords[v2])
                larga2 = abs(get(capa, u2, 0) - get(capa, v2, 0)) >= 2
                if larga1 || larga2
                    cruces_largos += 1
                else
                    cruces_locales += 1
                end
            end
        end

        # Preferir que los extremos de arcos largos queden en el borde superior o inferior de su capa
        if larga1
            for nodo in (u1, v1)
                c_idx = get(capa, nodo, -1)
                if haskey(grupos, c_idx) && length(grupos[c_idx]) >= 2
                    pos_idx = findfirst(==(nodo), grupos[c_idx])
                    if !isnothing(pos_idx)
                        dist_borde = min(pos_idx - 1, length(grupos[c_idx]) - pos_idx)
                        penal_interior += dist_borde * 2.0
                    end
                end
            end
        end
    end

    return cruces_locales * 100.0 + cruces_largos * 25.0 + golpes_nodo * 40.0 +
           penal_interior * 5.0 + longitud_total * 0.2
end

"""
Calcula automáticamente coordenadas `(x, y)` por capas (izquierda -> derecha)
optimizando el orden vertical de cada capa (método Sugiyama: baricentro + minimización
de cruces) para evitar que las conexiones choquen entre sí en cualquier grafo.
"""
function calcular_layout_grafo(g::GrafoPL, origen, destino)
    capa, desconectados = _asignar_capas_grafo(g, origen, destino)

    grupos = Dict{Int, Vector{Any}}()
    for n in g.nodos
        if haskey(capa, n)
            c_idx = capa[n]
            if !haskey(grupos, c_idx)
                grupos[c_idx] = Any[]
            end
            push!(grupos[c_idx], n)
        end
    end

    # Extraer aristas únicas no dirigidas para optimizar geometría sin duplicados
    vistas = Set{Tuple{String, String}}()
    aristas_unicas = Tuple{Any, Any}[]
    vecinos = Dict{Any, Set{Any}}(n => Set{Any}() for n in g.nodos)
    for a in g.arcos
        a.origen == a.destino && continue
        su, sv = string(a.origen), string(a.destino)
        clave = su <= sv ? (su, sv) : (sv, su)
        if !(clave in vistas)
            push!(vistas, clave)
            push!(aristas_unicas, (a.origen, a.destino))
        end
        push!(vecinos[a.origen], a.destino)
        push!(vecinos[a.destino], a.origen)
    end

    # Ajustar separación automáticamente si los nombres de nodos son largos
    max_len_etq = maximum(n -> length(string(n)), g.nodos)
    factor_etq = max_len_etq <= 2 ? 1.0 : min(1.6, 1.0 + 0.12 * (max_len_etq - 2))
    sep_x = 2.3 * factor_etq
    sep_y = 1.8 * factor_etq

    capas_ordenadas = sort(collect(keys(grupos)))

    # Paso 1: Barridos de baricentro (ida y vuelta)
    if length(capas_ordenadas) >= 2
        for _ in 1:4
            for k in 2:length(capas_ordenadas)
                c_act = capas_ordenadas[k]
                c_ant = capas_ordenadas[k - 1]
                pos_ant = Dict(n => i for (i, n) in enumerate(grupos[c_ant]))
                lista = grupos[c_act]
                orden_act = Dict(n => i for (i, n) in enumerate(lista))
                sort!(lista, by = n -> begin
                    vs = [pos_ant[v] for v in vecinos[n] if haskey(pos_ant, v)]
                    isempty(vs) ? Float64(orden_act[n]) : sum(vs) / length(vs)
                end)
            end
            for k in (length(capas_ordenadas) - 1):-1:1
                c_act = capas_ordenadas[k]
                c_sig = capas_ordenadas[k + 1]
                pos_sig = Dict(n => i for (i, n) in enumerate(grupos[c_sig]))
                lista = grupos[c_act]
                orden_act = Dict(n => i for (i, n) in enumerate(lista))
                sort!(lista, by = n -> begin
                    vs = [pos_sig[v] for v in vecinos[n] if haskey(pos_sig, v)]
                    isempty(vs) ? Float64(orden_act[n]) : sum(vs) / length(vs)
                end)
            end
        end
    end

    # Paso 2: Minimización exacta de cruces (permutaciones para m <= 5, intercambios para m > 5)
    mejor_puntaje = _puntuar_layout(grupos, desconectados, aristas_unicas, capa; sep_x=sep_x, sep_y=sep_y)
    mejoro = true
    pasadas = 0
    while mejoro && pasadas < 10
        mejoro = false
        pasadas += 1
        for c_idx in capas_ordenadas
            lista = grupos[c_idx]
            m = length(lista)
            m <= 1 && continue
            if m <= 5
                mejor_perm = copy(lista)
                for perm in _permutaciones(lista)
                    grupos[c_idx] = perm
                    sc = _puntuar_layout(grupos, desconectados, aristas_unicas, capa; sep_x=sep_x, sep_y=sep_y)
                    if sc < mejor_puntaje - 1e-6
                        mejor_puntaje = sc
                        mejor_perm = copy(perm)
                        mejoro = true
                    end
                end
                grupos[c_idx] = mejor_perm
            else
                for i in 1:m
                    for j in (i+1):m
                        lista[i], lista[j] = lista[j], lista[i]
                        sc = _puntuar_layout(grupos, desconectados, aristas_unicas, capa; sep_x=sep_x, sep_y=sep_y)
                        if sc < mejor_puntaje - 1e-6
                            mejor_puntaje = sc
                            mejoro = true
                        else
                            lista[i], lista[j] = lista[j], lista[i]
                        end
                    end
                end
            end
        end
    end

    return _coordenadas_desde_grupos(grupos, desconectados; sep_x=sep_x, sep_y=sep_y)
end

"""
Evalúa una curva de Bézier cuadrática entre `p0`, punto de control `p1` y `p2`.
"""
function _bezier_cuadratica(p0::Tuple{Float64, Float64}, p1::Tuple{Float64, Float64},
                            p2::Tuple{Float64, Float64}; n::Int=45)
    ts = range(0.0, 1.0, length=n)
    xs = [(1.0 - t)^2 * p0[1] + 2.0 * (1.0 - t) * t * p1[1] + t^2 * p2[1] for t in ts]
    ys = [(1.0 - t)^2 * p0[2] + 2.0 * (1.0 - t) * t * p1[2] + t^2 * p2[2] for t in ts]
    return xs, ys
end

"""
Distancia mínima desde una polilínea `(xs, ys)` hasta un punto `pt`.
"""
function _dist_min_curva_punto(xs::Vector{Float64}, ys::Vector{Float64}, pt::Tuple{Float64, Float64})
    dmin = Inf
    for k in eachindex(xs)
        d = hypot(xs[k] - pt[1], ys[k] - pt[2])
        if d < dmin
            dmin = d
        end
    end
    return dmin
end

"""
Cuenta los cruces interiores aproximados entre dos polilíneas (ignorando extremos compartidos).
"""
function _contar_cruces_polilineas(xs1::Vector{Float64}, ys1::Vector{Float64},
                                   xs2::Vector{Float64}, ys2::Vector{Float64})
    n1, n2 = length(xs1), length(xs2)
    (n1 < 4 || n2 < 4) && return 0
    idx1 = unique(round.(Int, range(2, n1 - 1, length=min(12, n1 - 2))))
    idx2 = unique(round.(Int, range(2, n2 - 1, length=min(12, n2 - 2))))
    cruces = 0
    for i in 1:(length(idx1) - 1)
        p1 = (xs1[idx1[i]], ys1[idx1[i]])
        p2 = (xs1[idx1[i + 1]], ys1[idx1[i + 1]])
        for j in 1:(length(idx2) - 1)
            p3 = (xs2[idx2[j]], ys2[idx2[j]])
            p4 = (xs2[idx2[j + 1]], ys2[idx2[j + 1]])
            if _segmentos_se_cruzan(p1, p2, p3, p4)
                cruces += 1
            end
        end
    end
    return cruces
end

"""
Calcula la trayectoria óptima (recta o curva Bézier suave) para un arco `u -> v`,
evitando atravesar nodos intermedios, separando pares opuestos y esquivando cruces.
"""
function _enrutar_curva_arco(u, v, pos::Dict, capa::Dict{Any, Int}, todos_nodos,
                             curvas_existentes, es_par_opuesto::Bool,
                             radio_corte::Float64, radio_nodo::Float64)
    p0 = (Float64(pos[u][1]), Float64(pos[u][2]))
    p2 = (Float64(pos[v][1]), Float64(pos[v][2]))
    dx, dy = p2[1] - p0[1], p2[2] - p0[2]
    dist = hypot(dx, dy)
    dist < 1e-9 && return nothing

    ux, uy = dx / dist, dy / dist
    nx, ny = -uy, ux  # Normal a la izquierda de u -> v

    otros_nodos = [w for w in todos_nodos if w != u && w != v]
    salta_capas = abs(get(capa, u, 0) - get(capa, v, 0)) >= 2

    # Construir curvaturas candidatas
    if es_par_opuesto
        # Pares dirigidos opuestos (ej. 3->4 y 4->3) se arquean simétricamente hacia su izquierda
        b1 = clamp(0.22 * dist, 1.05 * radio_nodo, 2.2 * radio_nodo)
        b2 = clamp(0.34 * dist, 1.45 * radio_nodo, 3.0 * radio_nodo)
        candidatos = [b1, b2]
    else
        xs_recta, ys_recta = _bezier_cuadratica(p0, (0.5 * (p0[1] + p2[1]), 0.5 * (p0[2] + p2[2])), p2; n=30)
        obstruida = false
        if length(xs_recta) > 6
            xs_int = xs_recta[3:end-2]
            ys_int = ys_recta[3:end-2]
            for w in otros_nodos
                pw = (Float64(pos[w][1]), Float64(pos[w][2]))
                if _dist_min_curva_punto(xs_int, ys_int, pw) < radio_nodo * 2.0
                    obstruida = true
                    break
                end
            end
        end

        if !obstruida && !salta_capas
            h_suave = max(1.1 * radio_nodo, 0.16 * dist)
            candidatos = [0.0, h_suave, -h_suave]
        else
            h1 = max(2.8 * radio_nodo, 0.28 * dist)
            h2 = max(4.4 * radio_nodo, 0.42 * dist)
            h3 = max(6.2 * radio_nodo, 0.56 * dist)
            candidatos = obstruida ? [h1, -h1, h2, -h2, h3, -h3] : [0.0, h1, -h1, h2, -h2, h3, -h3]
        end
    end

    ys_todos = [Float64(pos[w][2]) for w in todos_nodos]
    y_centro_grafo = 0.5 * (minimum(ys_todos) + maximum(ys_todos))

    mejor_curva = nothing
    mejor_costo = Inf

    for bend in candidatos
        p1 = (0.5 * (p0[1] + p2[1]) + nx * bend, 0.5 * (p0[2] + p2[2]) + ny * bend)
        xs_full, ys_full = _bezier_cuadratica(p0, p1, p2; n=45)

        d_ini = [hypot(xs_full[k] - p0[1], ys_full[k] - p0[2]) for k in eachindex(xs_full)]
        d_fin = [hypot(xs_full[k] - p2[1], ys_full[k] - p2[2]) for k in eachindex(xs_full)]
        i_ini = findfirst(d -> d >= radio_corte, d_ini)
        i_fin = findlast(d -> d >= radio_corte, d_fin)
        if isnothing(i_ini) || isnothing(i_fin) || i_fin <= i_ini + 2
            i_ini = 2
            i_fin = length(xs_full) - 1
        end
        xs = xs_full[i_ini:i_fin]
        ys = ys_full[i_ini:i_fin]

        # 1. Penalización por cercanía o colisión con otros nodos
        pen_nodo = 0.0
        for w in otros_nodos
            pw = (Float64(pos[w][1]), Float64(pos[w][2]))
            dw = _dist_min_curva_punto(xs, ys, pw)
            if dw < radio_nodo * 1.65
                pen_nodo += 500.0 + (radio_nodo * 1.65 - dw) * 300.0
            elseif dw < radio_nodo * 2.5
                pen_nodo += (radio_nodo * 2.5 - dw) * 40.0
            end
        end

        # 2. Penalización por cruces con arcos ya enrutados
        pen_cruces = 0.0
        for (ex_xs, ex_ys) in curvas_existentes
            pen_cruces += _contar_cruces_polilineas(xs, ys, ex_xs, ex_ys) * 80.0
        end

        # 3. Preferencia suave por mínima curvatura y por arquear hacia afuera en arcos largos
        pen_curva = abs(bend) * 2.5
        if salta_capas && abs(bend) > 1e-6
            y_medio_curva = 0.25 * p0[2] + 0.5 * p1[2] + 0.25 * p2[2]
            y_prom_extremos = 0.5 * (p0[2] + p2[2])
            if (y_prom_extremos >= y_centro_grafo && y_medio_curva < y_prom_extremos) ||
               (y_prom_extremos < y_centro_grafo && y_medio_curva > y_prom_extremos)
                pen_curva += 5.0
            end
        end

        costo_total = pen_nodo + pen_cruces + pen_curva
        if costo_total < mejor_costo
            mejor_costo = costo_total
            mejor_curva = (xs=xs, ys=ys, p0=p0, p1=p1, p2=p2, bend=bend)
        end
    end

    return mejor_curva
end

"""
Selecciona una posición `(lx, ly)` libre de colisiones para la etiqueta del peso de un arco,
evitando empalmes con nodos, otras etiquetas y otras líneas del grafo.
"""
function _elegir_posicion_etiqueta(xs::Vector{Float64}, ys::Vector{Float64}, bend::Float64,
                                   pos::Dict, todos_nodos, todas_curvas, idx_actual::Int,
                                   etiquetas_colocadas::Vector{Tuple{Float64, Float64}},
                                   radio_nodo::Float64)
    t_cands = [0.50, 0.44, 0.56, 0.38, 0.62, 0.32, 0.68]
    lados = bend >= 0.0 ? [1.0, -1.0] : [-1.0, 1.0]
    off = 0.82 * radio_nodo

    mejor_pt = (xs[cld(length(xs), 2)], ys[cld(length(ys), 2)])
    mejor_score = -Inf

    n_pts = length(xs)
    for (t_idx, t) in enumerate(t_cands)
        k = clamp(round(Int, 1 + t * (n_pts - 1)), 2, max(2, n_pts - 1))
        k_prev = max(1, k - 1)
        k_next = min(n_pts, k + 1)
        px, py = xs[k], ys[k]
        tx, ty = xs[k_next] - xs[k_prev], ys[k_next] - ys[k_prev]
        tn = hypot(tx, ty)
        nx, ny = tn < 1e-9 ? (0.0, 1.0) : (-ty / tn, tx / tn)

        for (s_idx, lado) in enumerate(lados)
            lx = px + lado * nx * off
            ly = py + lado * ny * off

            d_nodo = minimum(hypot(lx - Float64(pos[w][1]), ly - Float64(pos[w][2])) for w in todos_nodos)
            d_etq = isempty(etiquetas_colocadas) ? 10.0 :
                    minimum(hypot(lx - pl[1], ly - pl[2]) for pl in etiquetas_colocadas)

            d_otra_curva = 10.0
            for (ic, c_pair) in enumerate(todas_curvas)
                ic == idx_actual && continue
                dc = _dist_min_curva_punto(c_pair[1], c_pair[2], (lx, ly))
                if dc < d_otra_curva
                    d_otra_curva = dc
                end
            end

            score = 0.0
            umbral_nodo = radio_nodo * 1.95
            umbral_etq = radio_nodo * 1.85
            umbral_curva = radio_nodo * 0.85

            if d_nodo < umbral_nodo
                score -= 220.0 * (umbral_nodo - d_nodo)
            end
            if d_etq < umbral_etq
                score -= 320.0 * (umbral_etq - d_etq)
            end
            if d_otra_curva < umbral_curva
                score -= 110.0 * (umbral_curva - d_otra_curva)
            end

            score += min(d_nodo, 4.0 * radio_nodo) * 5.0 +
                     min(d_etq, 5.0 * radio_nodo) * 10.0 +
                     min(d_otra_curva, 2.5 * radio_nodo) * 8.0
            score -= (t_idx - 1) * 1.2 + (s_idx - 1) * 0.8

            if score > mejor_score
                mejor_score = score
                mejor_pt = (lx, ly)
            end
        end
    end

    return mejor_pt
end

"""
Devuelve un `Shape` circular exacto en coordenadas de datos.
"""
function _shape_circulo(cx::Float64, cy::Float64, r::Float64; n::Int=48)
    ang = range(0.0, 2.0 * pi, length=n + 1)[1:end-1]
    return Shape([cx + r * cos(a) for a in ang], [cy + r * sin(a) for a in ang])
end

"""
Devuelve un `Shape` poligonal para una punta de flecha estilizada y uniforme en cualquier backend.
"""
function _shape_flecha(tip_x::Float64, tip_y::Float64, tx::Float64, ty::Float64,
                       largo::Float64, semi_ancho::Float64)
    bx, by = tip_x - largo * tx, tip_y - largo * ty
    nx, ny = -ty, tx
    mx, my = tip_x - 0.78 * largo * tx, tip_y - 0.78 * largo * ty
    xs = [tip_x, bx + semi_ancho * nx, mx, bx - semi_ancho * nx]
    ys = [tip_y, by + semi_ancho * ny, my, by - semi_ancho * ny]
    return Shape(xs, ys)
end

"""
Devuelve un `Shape` rectangular compacto usado como fondo blanco detrás de cada peso.
"""
function _shape_pildora(cx::Float64, cy::Float64, ancho::Float64, alto::Float64)
    rx, ry = 0.5 * ancho, 0.5 * alto
    return Shape([cx - rx, cx + rx, cx + rx, cx - rx], [cy - ry, cy - ry, cy + ry, cy + ry])
end

"""
Grafica cualquier `GrafoPL` resaltando la ruta óptima (`x_sol[idx] > 0.5`):
- Optimiza automáticamente las posiciones de los nodos para minimizar cruces si `coords === nothing`.
- Enruta arcos largos y pares opuestos mediante curvas Bézier suaves que evitan nodos y cruces.
- Ubica automáticamente las etiquetas de peso sin empalmes y con fondo blanco legible.
"""
function graficar_grafo_solucion(
    g::GrafoPL,
    x_sol,
    origen,
    destino;
    coords=nothing,
    titulo="Ruta óptima en grafo",
    subtitulo="",
    guardar_como=nothing
)
    capa, _ = _asignar_capas_grafo(g, origen, destino)
    pos = isnothing(coords) ? calcular_layout_grafo(g, origen, destino) : coords

    # Calcular escala geométrica real a partir de la distancia mínima entre nodos
    n_nodos = length(g.nodos)
    d_min = Inf
    for i in 1:n_nodos
        p1 = pos[g.nodos[i]]
        for j in (i+1):n_nodos
            p2 = pos[g.nodos[j]]
            d = hypot(Float64(p2[1]) - Float64(p1[1]), Float64(p2[2]) - Float64(p1[2]))
            if d > 1e-6 && d < d_min
                d_min = d
            end
        end
    end
    if !isfinite(d_min)
        d_min = 1.8
    end

    max_len_etq = maximum(n -> length(string(n)), g.nodos)
    radio_base = clamp(0.165 * d_min, 0.18, 0.34)
    radio_nodo = max_len_etq <= 2 ? radio_base : min(0.28 * d_min, max(radio_base, 0.16 + 0.045 * max_len_etq))
    radio_corte = radio_nodo + 0.12 * radio_nodo
    arrow_len = 0.84 * radio_nodo
    arrow_hw  = 0.35 * radio_nodo

    # Construir lista unificada de conexiones dibujables (fusionando aristas no dirigidas inactivas)
    idx_por_par = Dict{Tuple{Any, Any}, Int}()
    for (idx, a) in enumerate(g.arcos)
        idx_por_par[(a.origen, a.destino)] = idx
    end

    dibujables = NamedTuple[]
    nd_vistas = Set{Tuple{Any, Any}}()

    for (idx, a) in enumerate(g.arcos)
        u, v, peso = a.origen, a.destino, a.peso
        u == v && continue

        es_nd = ((u, v) in g.aristas_no_dirigidas) && haskey(idx_por_par, (v, u))
        if es_nd
            idx_inv = idx_por_par[(v, u)]
            activo_uv = x_sol[idx] > 0.5
            activo_vu = x_sol[idx_inv] > 0.5
            if !activo_uv && !activo_vu
                if (v, u) in nd_vistas
                    continue
                end
                push!(nd_vistas, (u, v))
                push!(dibujables, (u=u, v=v, peso=peso, flecha=false, activo=false, opuesto=false))
            elseif !activo_uv && activo_vu
                continue
            else
                push!(dibujables, (u=u, v=v, peso=peso, flecha=true, activo=true, opuesto=false))
            end
        else
            es_opuesto = haskey(idx_por_par, (v, u)) && !((u, v) in g.aristas_no_dirigidas)
            push!(dibujables, (u=u, v=v, peso=peso, flecha=true, activo=(x_sol[idx] > 0.5), opuesto=es_opuesto))
        end
    end

    # Enrutar primero arcos cortos/locales y luego arcos que saltan capas para esquivar los locales
    orden_ruta = sortperm(dibujables, by = d -> abs(get(capa, d.u, 0) - get(capa, d.v, 0)))
    enrutados = Vector{Any}(undef, length(dibujables))
    curvas_existentes = Tuple{Vector{Float64}, Vector{Float64}}[]

    for idx_d in orden_ruta
        d = dibujables[idx_d]
        curva = _enrutar_curva_arco(
            d.u, d.v, pos, capa, g.nodos, curvas_existentes, d.opuesto, radio_corte, radio_nodo
        )
        enrutados[idx_d] = curva
        if !isnothing(curva)
            push!(curvas_existentes, (curva.xs, curva.ys))
        end
    end

    todas_curvas = [(isnothing(r) ? (Float64[], Float64[]) : (r.xs, r.ys)) for r in enrutados]

    # Calcular límites exactos incluyendo las curvas externas
    all_x = Float64[Float64(pos[n][1]) for n in g.nodos]
    all_y = Float64[Float64(pos[n][2]) for n in g.nodos]
    for r in enrutados
        isnothing(r) && continue
        append!(all_x, r.xs)
        append!(all_y, r.ys)
    end

    rango_x = max(maximum(all_x) - minimum(all_x), 1.0)
    rango_y = max(maximum(all_y) - minimum(all_y), 1.0)
    margen_x = max(2.6 * radio_nodo, 0.10 * rango_x)
    margen_sup = max(2.6 * radio_nodo, 0.18 * rango_y)
    margen_inf = isempty(subtitulo) ? margen_sup : max(3.6 * radio_nodo, 0.28 * rango_y)

    plt = plot(
        title=titulo,
        titlefontsize=12,
        legend=false,
        axis=false,
        grid=false,
        aspect_ratio=:equal,
        xlims=(minimum(all_x) - margen_x, maximum(all_x) + margen_x),
        ylims=(minimum(all_y) - margen_inf, maximum(all_y) + margen_sup),
        size=(940, 540)
    )

    # Dibujar primero conexiones inactivas y encima las activas de la ruta óptima
    orden_dibujo = vcat(
        [i for i in eachindex(dibujables) if !dibujables[i].activo],
        [i for i in eachindex(dibujables) if dibujables[i].activo]
    )

    etiquetas_colocadas = Tuple{Float64, Float64}[]
    etiquetas_pendientes = NamedTuple[]

    for i in orden_dibujo
        d = dibujables[i]
        curva = enrutados[i]
        isnothing(curva) && continue

        xs, ys = curva.xs, curva.ys
        col_arco = d.activo ? Plots.RGB(0.88, 0.11, 0.28) : Plots.RGB(0.60, 0.64, 0.69)
        grosor = d.activo ? 3.2 : 1.5

        if d.flecha && length(xs) >= 2
            tip_x, tip_y = xs[end], ys[end]
            k_prev = max(1, length(xs) - 2)
            tx, ty = tip_x - xs[k_prev], tip_y - ys[k_prev]
            tn = hypot(tx, ty)
            tx, ty = tn < 1e-9 ? (1.0, 0.0) : (tx / tn, ty / tn)

            idx_keep = [k for k in eachindex(xs) if hypot(xs[k] - tip_x, ys[k] - tip_y) >= 0.72 * arrow_len]
            xs_cuerpo = Float64[]
            ys_cuerpo = Float64[]
            if isempty(idx_keep)
                push!(xs_cuerpo, xs[1])
                push!(ys_cuerpo, ys[1])
            else
                append!(xs_cuerpo, xs[idx_keep])
                append!(ys_cuerpo, ys[idx_keep])
            end
            push!(xs_cuerpo, tip_x - 0.72 * arrow_len * tx)
            push!(ys_cuerpo, tip_y - 0.72 * arrow_len * ty)

            plot!(plt, xs_cuerpo, ys_cuerpo, color=col_arco, lw=grosor)
            plot!(plt, _shape_flecha(tip_x, tip_y, tx, ty, arrow_len, arrow_hw),
                  fillcolor=col_arco, linecolor=col_arco, lw=0.5)
        else
            plot!(plt, xs, ys, color=col_arco, lw=grosor)
        end

        lx, ly = _elegir_posicion_etiqueta(
            xs, ys, curva.bend, pos, g.nodos, todas_curvas, i, etiquetas_colocadas, radio_nodo
        )
        push!(etiquetas_colocadas, (lx, ly))
        etq = abs(d.peso - round(d.peso)) < 1e-6 ? string(round(Int, d.peso)) : string(round(d.peso, digits=2))
        push!(etiquetas_pendientes, (lx=lx, ly=ly, texto=etq, activo=d.activo))
    end

    # Dibujar etiquetas con fondo blanco suave encima de las líneas
    for et in etiquetas_pendientes
        ancho_p = max(0.90 * radio_nodo, (0.42 * length(et.texto) + 0.35) * radio_nodo)
        alto_p = 0.85 * radio_nodo
        plot!(plt, _shape_pildora(et.lx, et.ly, ancho_p, alto_p),
              fillcolor=:white, fillalpha=0.88, linealpha=0.0)
        col_txt = et.activo ? Plots.RGB(0.75, 0.07, 0.24) : Plots.RGB(0.15, 0.18, 0.22)
        annotate!(plt, et.lx, et.ly, text(et.texto, col_txt, 9))
    end

    # Dibujar nodos circulares exactos encima de todo
    for nodo in g.nodos
        xn, yn = Float64(pos[nodo][1]), Float64(pos[nodo][2])
        col_nodo = nodo == origen ? Plots.RGB(0.09, 0.64, 0.29) :
                   (nodo == destino ? Plots.RGB(0.92, 0.35, 0.05) : Plots.RGB(0.15, 0.39, 0.92))
        etq_nodo = string(nodo)
        tam_fuente = length(etq_nodo) <= 2 ? 11 : (length(etq_nodo) <= 4 ? 9 : 8)
        plot!(plt, _shape_circulo(xn, yn, radio_nodo),
              fillcolor=col_nodo, linecolor=:white, lw=2.0)
        annotate!(plt, xn, yn, text(etq_nodo, :white, tam_fuente))
    end

    if !isempty(subtitulo)
        x_centro = 0.5 * (minimum(all_x) + maximum(all_x))
        y_pie = minimum(all_y) - 0.62 * margen_inf
        annotate!(plt, x_centro, y_pie, text(subtitulo, Plots.RGB(0.25, 0.28, 0.32), 9))
    end

    if !isnothing(guardar_como)
        savefig(plt, guardar_como)
    end

    display(plt)
    return plt
end

"""
Resuelve cualquier `GrafoPL` mediante el método de Programación Lineal elegido:
- `metodo`: :dos_fases (recomendado), :gran_m o :simplex (redirige a Gran M)
- `objetivo`: :min (ruta más corta) o :max (ruta más larga en grafos acíclicos)
- `M_penalizacion`: penalización M para :gran_m (si es `nothing`, se escala automáticamente)
- `coords`: diccionario opcional `Dict(nodo => (x, y))` para fijar posiciones en la gráfica
"""
function resolver_grafo(
    g::GrafoPL,
    origen,
    destino;
    metodo::Symbol=:dos_fases,
    objetivo::Symbol=:min,
    M_penalizacion=nothing,
    coords=nothing,
    mostrar_planteamiento::Bool=true,
    mostrar_tablas::Bool=true,
    mostrar_reporte::Bool=true,
    graficar::Bool=true,
    guardar_grafica=nothing,
    regla_bland::Bool=false,
    max_iter::Int=500
)
    modelo = grafo_a_pl(g, origen, destino)

    if mostrar_planteamiento
        imprimir_planteamiento_grafo(g, origen, destino, modelo.nombres_vars; objetivo=objetivo)
    end

    res = resolver_pl(
        metodo,
        modelo.c,
        modelo.A,
        modelo.b,
        modelo.operadores;
        objetivo=objetivo,
        M_penalizacion=M_penalizacion,
        nombres_vars=modelo.nombres_vars,
        nombres_restricciones=modelo.nombres_restricciones,
        mostrar_tablas=mostrar_tablas,
        mostrar_reporte=mostrar_reporte,
        regla_bland=regla_bland,
        max_iter=max_iter
    )

    if res.estado == :optimo
        ruta_nodos, ruta_arcos_idx = imprimir_reporte_grafo(
            g, origen, destino, modelo.nombres_vars, res; objetivo=objetivo
        )

        plt = nothing
        if graficar
            arcos_str = join(
                ["$(modelo.nombres_vars[i])($(round(g.arcos[i].peso, digits=2)))" for i in ruta_arcos_idx],
                " + "
            )
            etq_obj = objetivo == :min ? "Ruta más corta" : "Ruta más larga"
            subtitulo = "Arcos activos ($(length(ruta_arcos_idx))/$(length(g.arcos))): $arcos_str = $(round(res.z, digits=2))"
            plt = graficar_grafo_solucion(
                g, res.x, origen, destino;
                coords=coords,
                titulo="$etq_obj: $(join(string.(ruta_nodos), " → "))  |  Z = $(round(res.z, digits=2))",
                subtitulo=subtitulo,
                guardar_como=guardar_grafica
            )
        end

        return merge(
            res,
            (
                grafo=g,
                modelo_pl=modelo,
                ruta_nodos=ruta_nodos,
                ruta_arcos=[g.arcos[i] for i in ruta_arcos_idx],
                plot_grafo=plt
            )
        )
    else
        println("\n⚠️ No se pudo construir una ruta óptima entre '$origen' y '$destino' (estado: $(res.estado)).")
        return merge(res, (grafo=g, modelo_pl=modelo, ruta_nodos=Any[], ruta_arcos=ArcoPL[], plot_grafo=nothing))
    end
end

"""
Atajo directo: define nodos, conexiones, origen, destino, si es dirigido o no dirigido,
y el método de PL en una sola llamada.
"""
function resolver_grafo(
    nodos,
    conexiones,
    origen,
    destino;
    dirigido::Bool=true,
    kwargs...
)
    g = construir_grafo(nodos, conexiones; dirigido=dirigido)
    return resolver_grafo(g, origen, destino; kwargs...)
end

"""
Atajo directo infiriendo los nodos automáticamente desde `conexiones`.
"""
function resolver_grafo(
    conexiones,
    origen,
    destino;
    dirigido::Bool=true,
    kwargs...
)
    g = construir_grafo(conexiones; dirigido=dirigido)
    return resolver_grafo(g, origen, destino; kwargs...)
end
