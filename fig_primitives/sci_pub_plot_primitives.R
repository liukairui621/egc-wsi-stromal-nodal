#!/usr/bin/env Rscript
# ==============================================================================
# sci_pub_plot_primitives.R (v1.6 — All-Preset Y-Axis Balance, WinAnsi/SVG-PDF Safe Symbols & Same-Row Header Lock)
# High-Density CAS Tier-1 / Tier-2-Top Bioinformatics Publication Primitives
# ("重脚本做确定性手脚 + 薄文字做高维科学大脑" — Anti-Dust One-Call Visual Library)
#
# Eliminates monotonous bare dot-whisker / matplotlib stick plots AND fixes patchwork
# `guide-box-top` title-gap chasms, panel crowding, and mechanical shelf-stacking:
#   1. SCI_PALETTES, theme_sci_pub(), theme_legend_inside() : Zero `guide-box-top` inflation!
#   2. style_sci_panel()                     : 3:1 Gestalt outer-to-inner breathing margins (26pt row / 24pt col gutter)
#   3. assemble_sci_bento()                  : 2D cross-row Bento spanning layouts (`(pA | (pB / pC))` + asymmetric presets)
#   4. sci_raincloud_panel()                 : Half-violin density + narrow box + donor jitter/paired lines
#   5. sci_complex_heatmap_grob()            : ComplexHeatmap + clinical top tracks + right effect bars -> patchwork!
#   6. sci_risk_triad_grob()                 : Waterfall risk + event track + gene heatmap triad (inside micro-legend)
#   7. sci_forest_table_grob()               : Capped <=1 per paper; blocks sensitivity/ablation pseudo-forests!
#   8. sci_umap_manifold_panel()             : ggrastr velvet micro-cloud OR 2D kernel density glow
#   9. sci_chord_network_grob()              : circlize chord diagram (ZERO overlapping edge numbers!)
#  10. sci_roc_with_inset_table(), sci_calibration_panel(), sci_dca_panel() : Unified aspect.ratio=1 + inside legends!
#  11. sci_scurve_rank_panel(), sci_effect_dot_heatmap(), sci_dumbbell_shift_panel(), sci_scatter_hull_panel()
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(grid)
  library(ggrepel)
  library(ggdist)
})

SCI_PALETTES <- list(
  npg = c("#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2", "#DC0000", "#7E6148"),
  lancet = c("#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A", "#ADB6B6"),
  jco = c("#0073C2", "#EFC000", "#868686", "#CD534C", "#7AA6DC", "#003C67", "#8F7700", "#3B3B3B"),
  teal_coral = c("#0F766E", "#C2410C", "#1D4ED8", "#7E22CE", "#B45309", "#374151", "#be123c", "#15803d")
)

get_sci_palette <- function(name = "npg", n = NULL) {
  pal <- SCI_PALETTES[[name]]
  if (is.null(pal)) pal <- SCI_PALETTES$npg
  if (is.null(n)) return(pal)
  if (n <= length(pal)) return(pal[seq_len(n)])
  grDevices::colorRampPalette(pal)(n)
}

.sci_init_publication_fonts <- function() {
  helv <- grDevices::pdfFonts()$Helvetica
  if (!is.null(helv)) {
    grDevices::pdfFonts("Liberation Sans" = helv, "Arial" = helv, "Helvetica" = helv)
  }
  ps_helv <- grDevices::postscriptFonts()$Helvetica
  if (!is.null(ps_helv)) {
    grDevices::postscriptFonts("Liberation Sans" = ps_helv, "Arial" = ps_helv, "Helvetica" = ps_helv)
  }
  fam <- "sans"
  if (requireNamespace("systemfonts", quietly = TRUE)) {
    fams <- unique(systemfonts::system_fonts()$family)
    if ("Arial" %in% fams) {
      fam <- "Arial"
    } else if ("Helvetica" %in% fams) {
      fam <- "Helvetica"
    } else if ("Liberation Sans" %in% fams) {
      fam <- "Liberation Sans"
    }
  }
  ggplot2::update_geom_defaults("text", list(family = fam))
  ggplot2::update_geom_defaults("label", list(family = fam))
  if (requireNamespace("ggrepel", quietly = TRUE)) {
    ggplot2::update_geom_defaults("text_repel", list(family = fam))
    ggplot2::update_geom_defaults("label_repel", list(family = fam))
  }
  fam
}

SCI_FONT_FAMILY <- .sci_init_publication_fonts()

theme_sci_pub <- function(base_size = 9.5, legend_pos = "bottom") {
  theme_classic(base_size = base_size, base_family = SCI_FONT_FAMILY) +
    theme(
      axis.line = element_line(colour = "#1F2937", linewidth = 0.45),
      axis.ticks = element_line(colour = "#1F2937", linewidth = 0.4),
      axis.text = element_text(colour = "#111827", size = base_size * 0.90),
      axis.title = element_text(colour = "#111827", face = "bold", size = base_size * 0.98),
      panel.grid.major.y = element_line(colour = "#F1F5F9", linewidth = 0.35),
      panel.grid.major.x = element_blank(),
      panel.background = element_rect(fill = "white", colour = NA),
      plot.background = element_rect(fill = "white", colour = NA),
      legend.position = legend_pos,
      legend.background = element_blank(),
      legend.key = element_blank(),
      legend.title = element_text(face = "bold", size = base_size * 0.88),
      legend.text = element_text(size = base_size * 0.85),
      legend.margin = margin(t = 1, r = 2, b = 1, l = 2),
      strip.background = element_rect(fill = "#F8FAFC", colour = "#CBD5E1", linewidth = 0.4),
      strip.text = element_text(face = "bold", colour = "#0F172A", size = base_size * 0.90)
    )
}

#' Place discrete 2-4 group legends cleanly INSIDE an empty plot quadrant (`guide-box-top` = 0pt!)
theme_legend_inside <- function(pos = "topright", ncol = 1, text_size = 8.0, bg_alpha = 0.86) {
  if (is.character(pos)) {
    pos <- match.arg(pos, c("topright", "topleft", "bottomright", "bottomleft"))
    xy <- switch(
      pos,
      topright    = c(0.97, 0.97),
      topleft     = c(0.03, 0.97),
      bottomright = c(0.97, 0.04),
      bottomleft  = c(0.03, 0.04)
    )
    just <- switch(
      pos,
      topright    = c(1, 1),
      topleft     = c(0, 1),
      bottomright = c(1, 0),
      bottomleft  = c(0, 0)
    )
  } else {
    xy <- as.numeric(pos)[1:2]
    just <- c(ifelse(xy[1] >= 0.5, 1, 0), ifelse(xy[2] >= 0.5, 1, 0))
  }
  theme(
    legend.position = "inside",
    legend.position.inside = xy,
    legend.justification = just,
    legend.direction = if (ncol > 1) "horizontal" else "vertical",
    legend.background = element_rect(fill = scales::alpha("#FFFFFF", bg_alpha), colour = NA),
    legend.key = element_blank(),
    legend.key.size = unit(3.4, "mm"),
    legend.spacing.y = unit(1.0, "pt"),
    legend.margin = margin(t = 2, r = 3, b = 2, l = 3),
    legend.title = element_text(face = "bold", size = text_size + 0.3, colour = "#0F172A"),
    legend.text = element_text(size = text_size, colour = "#1E293B")
  )
}

#' Internal balanced two-line centered text wrapper to prevent centered panel titles
#' from colliding with top-left panel tags or overflowing narrow sub-panels.
.sci_wrap_centered <- function(txt, max_chars = 32L) {
  if (is.null(txt) || !nzchar(txt) || grepl("\n", txt, fixed = TRUE) || nchar(txt) <= max_chars) {
    return(txt)
  }
  spaces <- gregexpr(" ", txt, fixed = TRUE)[[1]]
  if (length(spaces) == 1L && spaces[1] == -1L) return(txt)
  mid <- nchar(txt) / 2
  sp <- spaces[which.min(abs(spaces - mid))]
  paste0(substr(txt, 1L, sp - 1L), "\n", substr(txt, sp + 1L, nchar(txt)))
}

#' Native S3 ggplot2 build/gtable hooks: locks `tag` (Col 2) into the EXACT same gtable row
#' as `title` (Row 3, `vjust = 0.5`) with guaranteed horizontal tag clearance, while keeping
#' the returned object a 100% native `ggplot` so `patchwork` preserves cross-panel axis alignment!
.sci_ggplot_build_aligned <- function(plot, ...) {
  built <- NextMethod()
  if (!inherits(built, "sci_aligned_build")) {
    class(built) <- c("sci_aligned_build", class(built))
  }
  built
}

.sci_ggplot_gtable_aligned <- function(data) {
  gt <- NextMethod()
  i_title <- which(gt$layout$name == "title")
  i_tag   <- which(gt$layout$name == "tag")
  if (length(i_title) == 1L && length(i_tag) == 1L) {
    r_title <- gt$layout$t[i_title]
    r_old   <- gt$layout$t[i_tag]
    gt$layout$t[i_tag] <- r_title
    gt$layout$b[i_tag] <- gt$layout$b[i_title]
    if (r_old != r_title) {
      gt$heights[r_old] <- grid::unit(0, "pt")
    }
    gt$heights[r_title] <- grid::unit.pmax(
      gt$heights[r_title],
      grid::grobHeight(gt$grobs[[i_tag]]) + grid::unit(3, "pt")
    )
    l_tag <- gt$layout$l[i_tag]
    gt$widths[l_tag] <- grid::unit.pmax(
      gt$widths[l_tag],
      grid::grobWidth(gt$grobs[[i_tag]]) + grid::unit(7, "pt")
    )
  }
  gt
}

local({
  registerS3method("ggplot_build", "sci_aligned_ggplot", .sci_ggplot_build_aligned, envir = asNamespace("ggplot2"))
  registerS3method("ggplot_gtable", "sci_aligned_build", .sci_ggplot_gtable_aligned, envir = asNamespace("ggplot2"))
})

#' Align bold panel tag (A..H or Nature lowercase a..h) horizontally with centered panel title.
#' Enforces 3:1 Gestalt outer-to-inner breathing margins (`t=12, r=13, b=14, l=11` -> 26pt row / 24pt col gutter,
#' while keeping title-to-plot tight at 5.5pt so titles NEVER detach from their own plot or hug upper panels!).
style_sci_panel <- function(
  p, tag_label, title_text, subtitle_text = NULL,
  lowercase_tag = FALSE, title_size = 9.6, tag_size = 12.5, wrap_blackbox = FALSE,
  outer_margin = margin(t = 11, r = 12, b = 12, l = 10),
  max_title_chars = 32L, max_sub_chars = 46L
) {
  tag_final <- if (isTRUE(lowercase_tag)) tolower(tag_label) else toupper(tag_label)
  has_sub <- !is.null(subtitle_text) && nzchar(subtitle_text)
  title_wrapped <- .sci_wrap_centered(title_text, max_chars = max_title_chars)
  sub_wrapped   <- if (has_sub) .sci_wrap_centered(subtitle_text, max_chars = max_sub_chars) else NULL
  b_title_mar   <- if (has_sub) 2.0 else 5.5

  p_styled <- p +
    labs(
      title = title_wrapped,
      subtitle = sub_wrapped,
      tag = tag_final
    ) +
    theme(
      plot.title.position = "panel",
      plot.title = element_text(
        hjust = 0.5, vjust = 0.5, face = "bold", size = title_size, lineheight = 1.04,
        colour = "#0F172A", margin = margin(t = 1.5, b = b_title_mar)
      ),
      plot.subtitle = if (has_sub) {
        element_text(
          hjust = 0.5, vjust = 0.5, size = title_size * 0.80, lineheight = 1.04,
          colour = "#64748B", margin = margin(b = 5.5)
        )
      } else {
        element_blank()
      },
      plot.tag.location = "plot",
      plot.tag.position = "topleft",
      plot.tag = element_text(
        face = "bold", size = tag_size, hjust = 0, vjust = 0.5,
        colour = "#000000", margin = margin(t = 1.5, b = b_title_mar)
      ),
      plot.margin = outer_margin
    )

  if (!inherits(p_styled, "sci_aligned_ggplot")) {
    class(p_styled) <- c("sci_aligned_ggplot", class(p_styled))
  }

  if (isTRUE(wrap_blackbox)) {
    old_dev <- grDevices::dev.cur()
    grDevices::pdf(NULL)
    on.exit({
      grDevices::dev.off()
      if (old_dev > 1 && old_dev %in% grDevices::dev.list()) grDevices::dev.set(old_dev)
    }, add = TRUE)
    gt <- ggplot2::ggplotGrob(p_styled)
    if (exists("wrap_ggplot_grob", envir = asNamespace("patchwork"), inherits = FALSE)) {
      return(patchwork::wrap_ggplot_grob(gt))
    }
    return(patchwork::wrap_elements(full = gt))
  }

  p_styled
}

#' Normalize non-WinAnsi multi-byte math/Greek characters when rendering through standard
#' `grDevices::pdf(..., encoding = "WinAnsi.enc")`, preventing `.` / `...` glyph substitution
#' while keeping micro sign `\u00b5` (`µ`), `±`, `×`, `²`, `³`, `–`, `—` as native WinAnsi glyphs.
.sci_sanitize_winansi_str <- function(x) {
  if (!is.character(x) || length(x) == 0L) return(x)
  x <- gsub("\u03bc", "\u00b5", x, fixed = TRUE)  # Greek mu -> WinAnsi micro sign µ
  x <- gsub("\u2212", "-", x, fixed = TRUE)       # Unicode minus -> hyphen-minus
  x <- gsub("\u2265", ">=", x, fixed = TRUE)
  x <- gsub("\u2264", "<=", x, fixed = TRUE)
  x <- gsub("\u2260", "!=", x, fixed = TRUE)
  x <- gsub("\u2248", "~", x, fixed = TRUE)
  x <- gsub("\u0394", "Delta ", x, fixed = TRUE)
  x <- gsub("\u03b1", "alpha", x, fixed = TRUE)
  x <- gsub("\u03b2", "beta", x, fixed = TRUE)
  x <- gsub("\u03b3", "gamma", x, fixed = TRUE)
  x <- gsub("\u03bb", "lambda", x, fixed = TRUE)
  x <- gsub("\u03c1", "rho", x, fixed = TRUE)
  x <- gsub("\u03c4", "tau", x, fixed = TRUE)
  x <- gsub("\u03c7", "chi", x, fixed = TRUE)
  x <- gsub("Delta  ", "Delta ", x, fixed = TRUE)
  x
}

.sci_sanitize_df_for_winansi <- function(df) {
  if (!is.data.frame(df) || ncol(df) == 0L || nrow(df) == 0L) return(df)
  for (cn in names(df)) {
    col <- df[[cn]]
    if (is.character(col)) {
      df[[cn]] <- .sci_sanitize_winansi_str(col)
    } else if (is.factor(col)) {
      levels(col) <- .sci_sanitize_winansi_str(levels(col))
      df[[cn]] <- col
    }
  }
  df
}

.sci_sanitize_plot_for_winansi <- function(p) {
  old_cls <- class(p)
  old_free <- attr(p, "free_settings")
  old_pw_free <- attr(p, "patchwork_free_settings")
  if (inherits(p, "patchwork")) {
    if (!is.null(p$patches$plots) && length(p$patches$plots) > 0L) {
      for (idx in seq_along(p$patches$plots)) {
        p$patches$plots[[idx]] <- .sci_sanitize_plot_for_winansi(p$patches$plots[[idx]])
      }
    }
    if (is.character(p$patches$annotation$title)) p$patches$annotation$title <- .sci_sanitize_winansi_str(p$patches$annotation$title)
    if (is.character(p$patches$annotation$subtitle)) p$patches$annotation$subtitle <- .sci_sanitize_winansi_str(p$patches$annotation$subtitle)
    if (is.character(p$patches$annotation$caption)) p$patches$annotation$caption <- .sci_sanitize_winansi_str(p$patches$annotation$caption)
  }
  if (inherits(p, "gg")) {
    if (!is.null(p$labels)) {
      for (nm in names(p$labels)) {
        val <- p$labels[[nm]]
        if (is.character(val)) {
          p$labels[[nm]] <- .sci_sanitize_winansi_str(val)
        }
      }
    }
    if (is.data.frame(p$data)) {
      p$data <- .sci_sanitize_df_for_winansi(p$data)
    }
  }
  if (!identical(class(p), old_cls)) class(p) <- old_cls
  if (!is.null(old_free)) attr(p, "free_settings") <- old_free
  if (!is.null(old_pw_free)) attr(p, "patchwork_free_settings") <- old_pw_free
  p
}

#' Export publication-grade LZW TIFF (600 dpi), PNG preview (300 dpi), and Editable Vector PDF
#' Uses native `grDevices::pdf(..., version = "1.4", encoding = "WinAnsi.enc", useDingbats = FALSE, family = "Helvetica")`
#' instead of `cairo_pdf` (eliminating Cairo 72-dpi glyph-hinting kerning jitter while preserving full-alphabet
#' Illustrator editability and automatically normalizing non-WinAnsi UTF-8 math/Greek tokens!).
#' Optionally supports `pdf_backend = "svglite_rsvg"` when full multi-byte SVG->PDF conversion is desired.
save_sci_figure <- function(
  plot_obj, tiff_path = NULL, width_in = 7.50, height_in = 8.35,
  png_path = NULL, pdf_path = NULL, tiff_dpi = 600, png_dpi = 300,
  pdf_backend = c("native_helvetica", "svglite_rsvg")
) {
  pdf_backend <- match.arg(pdf_backend)
  if (!is.null(tiff_path) && nzchar(tiff_path)) {
    dir.create(dirname(tiff_path), recursive = TRUE, showWarnings = FALSE)
    ragg::agg_tiff(tiff_path, width = width_in, height = height_in, units = "in",
                   res = tiff_dpi, compression = "lzw", background = "white")
    print(plot_obj)
    grDevices::dev.off()
  }
  if (!is.null(png_path) && nzchar(png_path)) {
    dir.create(dirname(png_path), recursive = TRUE, showWarnings = FALSE)
    ragg::agg_png(png_path, width = width_in, height = height_in, units = "in",
                  res = png_dpi, background = "white")
    print(plot_obj)
    grDevices::dev.off()
  }
  if (!is.null(pdf_path) && nzchar(pdf_path)) {
    dir.create(dirname(pdf_path), recursive = TRUE, showWarnings = FALSE)
    rsvg_bin <- Sys.which("rsvg-convert")
    if (identical(pdf_backend, "svglite_rsvg") && requireNamespace("svglite", quietly = TRUE) && nzchar(rsvg_bin)) {
      tmp_svg <- tempfile(fileext = ".svg")
      on.exit(unlink(tmp_svg), add = TRUE)
      svglite::svglite(tmp_svg, width = width_in, height = height_in, bg = "white")
      print(plot_obj)
      grDevices::dev.off()
      system2(rsvg_bin, c("-f", "pdf", "-o", pdf_path, tmp_svg))
    } else {
      p_pdf <- .sci_sanitize_plot_for_winansi(plot_obj)
      grDevices::pdf(pdf_path, width = width_in, height = height_in, bg = "white",
                     version = "1.4", encoding = "WinAnsi.enc", useDingbats = FALSE, family = "Helvetica")
      print(p_pdf)
      grDevices::dev.off()
    }
  }
  invisible(TRUE)
}

#' Release a numeric-axis panel's left plot & label boundary when stacked above/below a wide
#' categorical-label panel (prevents the `Figure 3C` y-axis title chasm while keeping `Row 3` tag/title locked!)
free_sci_left <- function(p, type = "panel") {
  if (exists("free", envir = asNamespace("patchwork"), inherits = FALSE)) {
    return(patchwork::free(p, type = type, side = "l"))
  }
  p
}

.sci_y_tick_max_chars <- function(p) {
  if (!inherits(p, "gg") || inherits(p, "patchwork")) return(NA_integer_)
  tryCatch({
    b <- ggplot2::ggplot_build(p)
    lbls <- b$layout$panel_params[[1]]$y$get_labels()
    lbls <- as.character(lbls[!is.na(lbls)])
    if (length(lbls) == 0L) return(0L)
    lines <- unlist(strsplit(lbls, "\n", fixed = TRUE))
    if (length(lines) == 0L) return(0L)
    max(nchar(lines), na.rm = TRUE)
  }, error = function(e) NA_integer_)
}

.sci_balance_vertical_left_axes <- function(p_top, p_bot) {
  w_top <- .sci_y_tick_max_chars(p_top)
  w_bot <- .sci_y_tick_max_chars(p_bot)
  if (!is.na(w_top) && !is.na(w_bot)) {
    if (w_top >= 8L && w_bot > 0L && w_bot <= 5L) {
      p_bot <- free_sci_left(p_bot, type = "panel")
    } else if (w_bot >= 8L && w_top > 0L && w_top <= 5L) {
      p_top <- free_sci_left(p_top, type = "panel")
    }
  }
  list(top = p_top, bot = p_bot)
}

#' 2D Spanning Bento Mosaic Composer (Eliminates mechanical equal-height shelf stacking!)
#' Supports asymmetric 2D cross-row spanning presets where Hero panels span 2 rows alongside stacked Satellites:
#'   - "hero_left_3"       (3 panels): Left Hero A spans 2 rows | Right stacks B / C
#'   - "hero_right_3"      (3 panels): Left stacks A / B | Right Hero C spans 2 rows
#'   - "asymmetric_quad_4" (4 panels): Top (1 : 1.42) / Bottom (1.22 : 1) staggered interlock
#'   - "hero_left_4"       (4 panels): Top (Hero A spanning 2 sub-rows | (B / C)) / Bottom wide D
#'   - "clinical_2_over_3" (5 panels): Top (A | wide Hero B) / Bottom unified 1:1:1 triad (C | D | E)
#'   - "bento_5_hero_tl"   (5 panels): Top (Hero A spanning 2 sub-rows | (B / C)) / Bottom (wide D | E)
#'   - "bento_6_spatial"   (6 panels): Top (Hero A spanning 2 sub-rows | (B / C)) / Bottom (Hero D | E | F)
#'   - "clinical_triad_6"  (6 panels): Aligned 2x3 with wide left anchor (1.62 : 1 : 1) and generous row corridor
assemble_sci_bento <- function(
  panels, preset = "auto", collect_guides = FALSE,
  figure_margin = margin(10, 12, 10, 12), balance_left_axes = TRUE
) {
  stopifnot(is.list(panels), length(panels) >= 2)
  n <- length(panels)
  if (identical(preset, "auto")) {
    preset <- switch(
      as.character(n),
      "2" = "pair_asymmetric",
      "3" = "hero_left_3",
      "4" = "asymmetric_quad_4",
      "5" = "bento_5_hero_tl",
      "6" = "bento_6_spatial",
      "custom_grid"
    )
  }

  .bal <- function(i, j) {
    if (isTRUE(balance_left_axes) && n >= max(i, j)) {
      pr <- .sci_balance_vertical_left_axes(panels[[i]], panels[[j]])
      panels[[i]] <<- pr$top; panels[[j]] <<- pr$bot
    }
  }
  switch(
    preset,
    hero_left_3       = .bal(2L, 3L),
    hero_right_3      = .bal(1L, 2L),
    asymmetric_quad_4 = .bal(1L, 3L),
    hero_left_4       = { .bal(2L, 3L); .bal(1L, 4L) },
    clinical_2_over_3 = .bal(1L, 3L),
    bento_5_hero_tl   = { .bal(2L, 3L); .bal(1L, 4L) },
    bento_6_spatial   = { .bal(2L, 3L); .bal(1L, 4L) },
    clinical_triad_6  = { .bal(1L, 4L); .bal(2L, 5L); .bal(3L, 6L) },
    NULL
  )

  .flat_bento <- function(k, design_str, w = NULL, h = NULL) {
    pls <- stats::setNames(panels[seq_len(k)], LETTERS[seq_len(k)])
    patchwork::wrap_plots(pls, design = design_str, widths = w, heights = h)
  }

  composed <- switch(
    preset,
    pair_asymmetric   = .flat_bento(2L, "AB", w = c(1.32, 1.0)),
    hero_left_3       = .flat_bento(3L, "AB\nAC", w = c(1.22, 1.0), h = c(1.0, 1.0)),
    hero_right_3      = .flat_bento(3L, "AC\nBC", w = c(1.0, 1.22), h = c(1.0, 1.0)),
    asymmetric_quad_4 = .flat_bento(4L, "AAAAABBBBBBB\nCCCCCCCDDDDD", h = c(1.06, 1.0)),
    hero_left_4       = .flat_bento(4L, "AAAAAABBBBB\nAAAAAACCCCC\nDDDDDDDDDDD", h = c(0.925, 0.925, 0.95)),
    clinical_2_over_3 = .flat_bento(5L, "AAAAABBBBBBB\nCCCCDDDDEEEE", h = c(1.15, 1.0)),
    bento_5_hero_tl   = .flat_bento(5L, "AAAAAAABBBBB\nAAAAAAACCCCC\nDDDDDDDDEEEE", h = c(0.91, 0.91, 1.05)),
    bento_6_spatial   = .flat_bento(6L, "AAAAAAAABBBBBB\nAAAAAAAACCCCCC\nDDDDDDEEEEFFFF", h = c(0.925, 0.925, 1.05)),
    clinical_triad_6  = .flat_bento(6L, "ABC\nDEF", w = c(1.62, 1.0, 1.0), h = c(1.10, 1.0)),
    patchwork::wrap_plots(panels, ncol = min(3L, n))
  )

  if (isTRUE(collect_guides)) {
    composed <- composed + plot_layout(guides = "collect") & theme(legend.position = "bottom", legend.direction = "horizontal")
  }
  composed + plot_annotation(theme = theme(plot.margin = figure_margin))
}

#' 1. Raincloud Plot (Half-eye kernel density + narrow boxplot + individual donor points / optional paired lines)
sci_raincloud_panel <- function(
  df, x_col, y_col, fill_col = NULL, pair_col = NULL,
  xlab = "", ylab = "Expression / Score", stat_note = NULL,
  palette = "npg", tag = NULL, title = NULL, lowercase_tag = FALSE
) {
  if (is.null(fill_col)) fill_col <- x_col
  df[[x_col]] <- as.factor(df[[x_col]])
  df[[fill_col]] <- as.factor(df[[fill_col]])
  n_grp <- length(levels(df[[fill_col]]))
  cols <- get_sci_palette(palette, n_grp)

  p <- ggplot(df, aes(x = .data[[x_col]], y = .data[[y_col]], fill = .data[[fill_col]], colour = .data[[fill_col]]))
  if (!is.null(pair_col) && pair_col %in% colnames(df)) {
    p <- p + geom_line(aes(group = .data[[pair_col]]), colour = "#94A3B8", alpha = 0.45, linewidth = 0.35, position = position_nudge(x = -0.14))
  }
  p <- p +
    ggdist::stat_halfeye(
      adjust = 0.75, width = 0.48, .width = 0, justification = -0.22,
      point_colour = NA, alpha = 0.78, colour = NA
    ) +
    geom_boxplot(
      width = 0.14, outlier.shape = NA, alpha = 0.92,
      colour = "#1E293B", fill = "white", linewidth = 0.42
    ) +
    geom_point(
      position = position_jitter(width = 0.055, height = 0, seed = 42),
      size = 1.25, alpha = 0.72, shape = 16
    ) +
    scale_fill_manual(values = cols) +
    scale_colour_manual(values = cols) +
    labs(x = xlab, y = ylab) +
    theme_sci_pub(legend_pos = "none")

  if (!is.null(stat_note) && nzchar(stat_note)) {
    y_rng <- range(df[[y_col]], na.rm = TRUE)
    y_top <- y_rng[2] + 0.10 * diff(y_rng)
    p <- p +
      coord_cartesian(ylim = c(y_rng[1], y_rng[2] + 0.16 * diff(y_rng))) +
      annotate("text", x = (n_grp + 1) / 2, y = y_top, label = stat_note, size = 2.9, fontface = "italic", colour = "#1E293B")
  }
  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p, tag, title, lowercase_tag = lowercase_tag))
  p
}

#' 2. ComplexHeatmap -> Patchwork Grob Wrapper (with top clinical annotations & optional right effect bars)
sci_complex_heatmap_grob <- function(
  mat, sample_anno_df = NULL, row_effect_vec = NULL, col_split = NULL, row_split = NULL,
  z_lim = 2.2, name_legend = "Z-score", tag = NULL, title = NULL, lowercase_tag = FALSE
) {
  suppressPackageStartupMessages({
    library(ComplexHeatmap)
    library(circlize)
  })
  col_fun <- circlize::colorRamp2(c(-z_lim, 0, z_lim), c("#2166AC", "#F8FAFC", "#B2182B"))

  top_ha <- NULL
  if (!is.null(sample_anno_df) && ncol(sample_anno_df) > 0) {
    anno_cols <- list()
    pal_pool <- c("#0F766E", "#C2410C", "#1D4ED8", "#7E22CE", "#EAB308", "#be123c", "#475569", "#0284c7")
    p_idx <- 1
    for (cn in colnames(sample_anno_df)) {
      v <- sample_anno_df[[cn]]
      if (is.numeric(v)) {
        vr <- range(v, na.rm = TRUE)
        anno_cols[[cn]] <- circlize::colorRamp2(c(vr[1], mean(vr), vr[2]), c("#E2E8F0", "#60A5FA", "#1E3A8A"))
      } else {
        lvls <- unique(as.character(v[!is.na(v)]))
        assigned <- pal_pool[((seq_along(lvls) - 1 + p_idx - 1) %% length(pal_pool)) + 1]
        names(assigned) <- lvls
        anno_cols[[cn]] <- assigned
        p_idx <- p_idx + length(lvls)
      }
    }
    top_ha <- ComplexHeatmap::HeatmapAnnotation(
      df = sample_anno_df,
      col = anno_cols,
      annotation_name_gp = gpar(fontsize = 8, fontface = "bold"),
      simple_anno_size = unit(3.2, "mm"),
      border = FALSE
    )
  }

  right_ha <- NULL
  if (!is.null(row_effect_vec)) {
    bar_cols <- ifelse(row_effect_vec >= 0, "#B2182B", "#2166AC")
    right_ha <- ComplexHeatmap::rowAnnotation(
      Effect = ComplexHeatmap::anno_barplot(
        row_effect_vec, baseline = 0, border = FALSE,
        gp = gpar(fill = bar_cols, col = NA), width = unit(16, "mm")
      ),
      annotation_name_gp = gpar(fontsize = 8, fontface = "bold")
    )
  }

  ht <- ComplexHeatmap::Heatmap(
    mat,
    name = name_legend,
    col = col_fun,
    top_annotation = top_ha,
    right_annotation = right_ha,
    column_split = col_split,
    row_split = row_split,
    show_column_names = (ncol(mat) <= 24),
    row_names_gp = gpar(fontsize = 8.2, fontface = "italic"),
    column_names_gp = gpar(fontsize = 7.5),
    column_title_gp = gpar(fontsize = 8.8, fontface = "bold"),
    row_title_gp = gpar(fontsize = 8.5, fontface = "bold"),
    cluster_columns = is.null(col_split),
    show_row_dend = FALSE,
    show_column_dend = FALSE,
    border = "#334155",
    heatmap_legend_param = list(direction = "horizontal", title_gp = gpar(fontsize = 8, fontface = "bold"), labels_gp = gpar(fontsize = 7.5))
  )

  old_dev <- grDevices::dev.cur()
  grDevices::pdf(NULL)
  g_ht <- grid::grid.grabExpr(ComplexHeatmap::draw(ht, heatmap_legend_side = "bottom", annotation_legend_side = "right", merge_legend = TRUE, background = "transparent"))
  grDevices::dev.off()
  if (old_dev > 1 && old_dev %in% grDevices::dev.list()) grDevices::dev.set(old_dev)
  p_wrap <- ggplot() + annotation_custom(g_ht) + theme_void()
  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p_wrap, tag, title, lowercase_tag = lowercase_tag, wrap_blackbox = TRUE))
  patchwork::wrap_elements(full = g_ht)
}

#' 3. Publication Table-Embedded Forest Plot (Zebra-striped text columns + CI forest + optional Meta Diamond)
#' NOTE (v3.2 Anti-Pseudo-Forest Iron Law): Strictly capped at <= 1 panel across ALL Main Figures, reserved
#' ONLY for >= 3 distinct independent cohorts (1 row per cohort) or 1 multivariable clinical covariate comparison.
#' Confounder ladders, ablation checklists, and repeated single-cohort endpoints MUST go to Supplementary_Tables.xlsx!
sci_forest_table_grob <- function(
  df, label_col, sub_col = NULL, n_col = NULL,
  est_col = "est", low_col = "low", high_col = "high", p_col = "p_txt", summary_col = NULL,
  null_val = 1.0, log_scale = FALSE, xlab = "Adjusted Effect (95% CI)",
  subtitle = NULL, tag = NULL, title = NULL, lowercase_tag = FALSE,
  allow_supplementary = FALSE
) {
  df <- df[seq_len(nrow(df)), , drop = FALSE]
  df$row_idx <- rev(seq_len(nrow(df)))
  df$sig_flag <- ifelse((df[[low_col]] > null_val) | (df[[high_col]] < null_val), "Sig", "NS")
  df$is_meta <- if (!is.null(summary_col) && summary_col %in% colnames(df)) as.logical(df[[summary_col]]) else FALSE
  df$est_fmt <- sprintf("%.2f (%.2f–%.2f)", df[[est_col]], df[[low_col]], df[[high_col]])
  df$full_label <- if (!is.null(sub_col) && sub_col %in% colnames(df)) {
    ifelse(nzchar(as.character(df[[sub_col]])), paste0(df[[label_col]], " (", df[[sub_col]], ")"), as.character(df[[label_col]]))
  } else {
    as.character(df[[label_col]])
  }
  if (!is.null(n_col) && n_col %in% colnames(df)) {
    df$full_label <- paste0(df$full_label, " (n=", df[[n_col]], ")")
  }

  if (!isTRUE(allow_supplementary)) {
    hdr_blob <- paste(c(title, subtitle), collapse = " ")
    reg_labels <- df$full_label[!df$is_meta]
    if (grepl("confounder\\s+control|coordinate[\\s\\-]+ablation|\\bablation\\b|sensitivity\\s+analysis|robustness\\s+check", hdr_blob, ignore.case = TRUE) ||
        sum(grepl("\\bablation\\b|mean[\\s\\-]+pooling|\\bunadjusted\\b|\\badjusted\\s*:|\\badj\\.", reg_labels, ignore.case = TRUE)) >= 2) {
      stop(
        "[G7_AUDIT_SENSITIVITY_PSEUDO_FOREST] sci_forest_table_grob(): Confounder-adjustment ladders, ablation checklists, ",
        "and unadjusted-vs-adjusted sensitivity stacks are STRICTLY FORBIDDEN in formal Main Figures! ",
        "Move sensitivity/ablation rows to Supplementary_Tables.xlsx and plot real distributions (KM, calibration, scatter+density, or fold raincloud) in Main Figures."
      )
    }
    cohort_Ids <- regmatches(
      reg_labels,
      regexpr("\\b(?:GSE[0-9]+|TCGA-[A-Z0-9]+|E-MTAB-[0-9]+|CPTAC(?:-[A-Z0-9]+)?|ICGC(?:-[A-Z0-9]+)?|METABRIC|CGGA(?:_[0-9]+)?|TARGET-[A-Z0-9]+)\\b", reg_labels)
    )
    if (length(cohort_Ids) > 0 && any(table(cohort_Ids) >= 2)) {
      dup_coh <- names(which(table(cohort_Ids) >= 2))[1]
      stop(
        sprintf("[G7_AUDIT_SENSITIVITY_PSEUDO_FOREST] sci_forest_table_grob(): Cohort '%s' is repeated across multiple rows in a Main-Figure forest plot! ", dup_coh),
        "A main-figure multi-cohort forest plot MUST represent independent cohorts with strictly 1 primary-endpoint row per cohort; move alternate endpoints/adjustments to Supplementary_Tables.xlsx."
      )
    }
  }

  zebra_df <- df[df$row_idx %% 2 == 0, , drop = FALSE]
  reg_df <- df[!df$is_meta, , drop = FALSE]
  meta_df <- df[df$is_meta, , drop = FALSE]

  p_forest <- ggplot(df, aes(y = row_idx)) +
    geom_rect(
      data = zebra_df,
      aes(ymin = row_idx - 0.46, ymax = row_idx + 0.46, xmin = -Inf, xmax = Inf),
      inherit.aes = FALSE, fill = "#F1F5F9"
    ) +
    geom_vline(xintercept = null_val, linetype = "dashed", colour = "#64748B", linewidth = 0.45) +
    geom_errorbar(
      data = reg_df,
      aes(xmin = .data[[low_col]], xmax = .data[[high_col]], colour = sig_flag),
      width = 0.22, linewidth = 0.65, orientation = "y"
    ) +
    geom_point(data = reg_df, aes(x = .data[[est_col]], colour = sig_flag), size = 2.4, shape = 18)

  if (nrow(meta_df) > 0) {
    poly_list <- lapply(seq_len(nrow(meta_df)), function(i) {
      r <- meta_df[i, ]
      data.frame(
        grp = i,
        x = c(r[[low_col]], r[[est_col]], r[[high_col]], r[[est_col]]),
        y = c(r$row_idx, r$row_idx + 0.26, r$row_idx, r$row_idx - 0.26)
      )
    })
    poly_df <- do.call(rbind, poly_list)
    p_forest <- p_forest +
      geom_polygon(data = poly_df, aes(x = x, y = y, group = grp), inherit.aes = FALSE, fill = "#0F766E", colour = "#0F172A", linewidth = 0.45)
  }

  p_forest <- p_forest +
    scale_colour_manual(values = c("Sig" = "#B91C1C", "NS" = "#334155")) +
    scale_y_continuous(
      breaks = df$row_idx,
      labels = df$full_label,
      sec.axis = sec_axis(~., breaks = df$row_idx, labels = if (!is.null(p_col) && p_col %in% colnames(df)) paste0(df$est_fmt, "  ", df[[p_col]]) else df$est_fmt)
    ) +
    labs(x = xlab, y = NULL) +
    theme_sci_pub(legend_pos = "none") +
    theme(
      axis.line.y = element_blank(),
      axis.ticks.y = element_blank(),
      axis.text.y.left = element_text(hjust = 1, face = "bold", size = 8.2, colour = "#0F172A"),
      axis.text.y.right = element_text(hjust = 0, family = "sans", size = 7.8, colour = "#1E293B"),
      panel.grid.major.y = element_blank()
    )

  if (isTRUE(log_scale)) p_forest <- p_forest + scale_x_log10()
  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p_forest, tag, title, subtitle_text = subtitle, lowercase_tag = lowercase_tag))
  p_forest
}

#' 4. Clinical 3-Track Risk Waterfall + Survival/Response Status + Feature Heatmap Triad
sci_risk_triad_grob <- function(
  df, score_col, time_col, event_col, gene_cols,
  cutpoint = NULL, time_ylab = "Follow-up Time",
  tag = NULL, title = NULL, lowercase_tag = FALSE
) {
  ord <- order(df[[score_col]], decreasing = FALSE)
  d <- df[ord, , drop = FALSE]
  d$rank_x <- seq_len(nrow(d))
  if (is.null(cutpoint)) cutpoint <- stats::median(d[[score_col]], na.rm = TRUE)
  d$risk_grp <- ifelse(d[[score_col]] >= cutpoint, "High", "Low")
  cut_x <- sum(d$risk_grp == "Low", na.rm = TRUE) + 0.5

  p1 <- ggplot(d, aes(x = rank_x, y = .data[[score_col]], colour = risk_grp)) +
    geom_point(size = 0.9) +
    geom_hline(yintercept = cutpoint, linetype = "dashed", colour = "#475569", linewidth = 0.4) +
    geom_vline(xintercept = cut_x, linetype = "dotted", colour = "#475569", linewidth = 0.4) +
    scale_colour_manual(values = c("Low" = "#0F766E", "High" = "#B91C1C"), name = NULL) +
    labs(x = NULL, y = "Score") +
    theme_sci_pub(base_size = 8.5, legend_pos = "none") +
    theme_legend_inside("topleft", ncol = 2, text_size = 7.6) +
    theme(axis.text.x = element_blank(), axis.ticks.x = element_blank(), axis.line.x = element_blank(), plot.margin = margin(2, 6, 1, 6))

  d$ev_lbl <- ifelse(d[[event_col]] == 1, "Event", "Censored / Non-event")
  p2 <- ggplot(d, aes(x = rank_x, y = .data[[time_col]], colour = ev_lbl)) +
    geom_point(size = 0.95, alpha = 0.82) +
    geom_vline(xintercept = cut_x, linetype = "dotted", colour = "#475569", linewidth = 0.4) +
    scale_colour_manual(values = c("Censored / Non-event" = "#3B82F6", "Event" = "#DC2626"), name = NULL) +
    labs(x = NULL, y = time_ylab) +
    theme_sci_pub(base_size = 8.5, legend_pos = "right") +
    theme(axis.text.x = element_blank(), axis.ticks.x = element_blank(), axis.line.x = element_blank(), plot.margin = margin(1, 6, 1, 6))

  # Long-format Z-scored gene strip
  g_list <- lapply(gene_cols, function(g) {
    zv <- as.numeric(scale(d[[g]]))
    zv <- pmax(pmin(zv, 2.2), -2.2)
    data.frame(rank_x = d$rank_x, gene = g, z = zv, stringsAsFactors = FALSE)
  })
  gdf <- do.call(rbind, g_list)
  gdf$gene <- factor(gdf$gene, levels = rev(gene_cols))
  p3 <- ggplot(gdf, aes(x = rank_x, y = gene, fill = z)) +
    geom_raster() +
    scale_fill_gradient2(low = "#2166AC", mid = "#F8FAFC", high = "#B2182B", midpoint = 0, name = "Z") +
    labs(x = sprintf("Patients Ordered by Score (N = %d)", nrow(d)), y = NULL) +
    theme_sci_pub(base_size = 8.5, legend_pos = "right") +
    theme(axis.text.y = element_text(face = "italic", size = 7.8), plot.margin = margin(1, 6, 4, 6))

  comb <- (p1 / p2 / p3) + plot_layout(heights = c(1.1, 1.0, 1.25))
  if (!is.null(tag) && !is.null(title)) {
    comb <- comb + plot_annotation(
      title = title, tag_levels = NULL,
      theme = theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 10.5))
    )
    return(patchwork::wrap_elements(full = patchwork::patchworkGrob(comb)) +
      labs(tag = if (isTRUE(lowercase_tag)) tolower(tag) else toupper(tag)) +
      theme(plot.tag = element_text(face = "bold", size = 13.5)))
  }
  comb
}

#' 5. Single-Cell UMAP Manifold (Velvet Raster Micro-Cloud OR Dark/Light Kernel Density Glow like Ref Fig 13)
sci_umap_manifold_panel <- function(
  df, x_col = "UMAP1", y_col = "UMAP2", group_col = "cell_type", score_col = NULL,
  mode = c("velvet_cluster", "kernel_glow"), dark_bg = FALSE,
  palette = "npg", tag = NULL, title = NULL, lowercase_tag = FALSE
) {
  mode <- match.arg(mode)
  xr <- range(df[[x_col]], na.rm = TRUE)
  yr <- range(df[[y_col]], na.rm = TRUE)
  dx <- diff(xr)
  dy <- diff(yr)

  # Cluster centroids for clean direct on-map labels
  cent_df <- NULL
  if (!is.null(group_col) && group_col %in% colnames(df)) {
    sp <- split(df, df[[group_col]])
    cent_df <- do.call(rbind, lapply(names(sp), function(k) {
      sub <- sp[[k]]
      data.frame(
        grp = k,
        cx = stats::median(sub[[x_col]], na.rm = TRUE),
        cy = stats::median(sub[[y_col]], na.rm = TRUE),
        stringsAsFactors = FALSE
      )
    }))
  }

  if (mode == "velvet_cluster") {
    n_g <- length(unique(df[[group_col]]))
    cols <- get_sci_palette(palette, n_g)
    p <- ggplot(df, aes(x = .data[[x_col]], y = .data[[y_col]], colour = .data[[group_col]]))
    if (requireNamespace("ggrastr", quietly = TRUE)) {
      p <- p + ggrastr::geom_point_rast(size = 0.35, alpha = 0.78, raster.dpi = 300)
    } else {
      p <- p + geom_point(size = 0.35, alpha = 0.78)
    }
    p <- p + scale_colour_manual(values = cols)
    if (!is.null(cent_df)) {
      p <- p + ggrepel::geom_label_repel(
        data = cent_df, aes(x = cx, y = cy, label = grp), inherit.aes = FALSE,
        size = 2.65, fontface = "bold", fill = scales::alpha("white", 0.82),
        label.size = 0.15, colour = "#0F172A", box.padding = 0.2, max.overlaps = Inf, seed = 42
      )
    }
  } else {
    # Kernel density glow (Reference Fig 13 style)
    p <- ggplot(df, aes(x = .data[[x_col]], y = .data[[y_col]])) +
      stat_density_2d(aes(fill = after_stat(ndensity)), geom = "raster", contour = FALSE, n = 180) +
      stat_density_2d(colour = if (dark_bg) "white" else "#334155", linetype = "dashed", linewidth = 0.28, bins = 5, alpha = 0.65) +
      scale_fill_viridis_c(option = "magma", name = "Density")
    if (!is.null(cent_df)) {
      p <- p + ggrepel::geom_text_repel(
        data = cent_df, aes(x = cx, y = cy, label = grp), inherit.aes = FALSE,
        size = 2.75, fontface = "bold", colour = if (dark_bg) "white" else "#0F172A",
        bg.color = if (dark_bg) "black" else "white", bg.r = 0.12, seed = 42
      )
    }
  }

  # Minimalist L-shaped UMAP corner arrows (eliminates clunky full axis box)
  ax_x0 <- xr[1] - 0.02 * dx
  ax_y0 <- yr[1] - 0.02 * dy
  arrow_col <- if (dark_bg && mode == "kernel_glow") "white" else "#0F172A"
  bg_col <- if (dark_bg && mode == "kernel_glow") "#09090B" else "white"

  p <- p +
    annotate("segment", x = ax_x0, xend = ax_x0 + 0.18 * dx, y = ax_y0, yend = ax_y0,
             colour = arrow_col, linewidth = 0.55, arrow = arrow(length = unit(1.6, "mm"), type = "closed")) +
    annotate("segment", x = ax_x0, xend = ax_x0, y = ax_y0, yend = ax_y0 + 0.18 * dy,
             colour = arrow_col, linewidth = 0.55, arrow = arrow(length = unit(1.6, "mm"), type = "closed")) +
    annotate("text", x = ax_x0 + 0.09 * dx, y = ax_y0 - 0.045 * dy, label = x_col, size = 2.5, fontface = "bold", colour = arrow_col) +
    annotate("text", x = ax_x0 - 0.045 * dx, y = ax_y0 + 0.09 * dy, label = y_col, size = 2.5, fontface = "bold", angle = 90, colour = arrow_col) +
    coord_cartesian(xlim = c(xr[1] - 0.12 * dx, xr[2] + 0.06 * dx), ylim = c(yr[1] - 0.12 * dy, yr[2] + 0.06 * dy), expand = FALSE) +
    theme_void() +
    theme(
      panel.background = element_rect(fill = bg_col, colour = NA),
      plot.background = element_rect(fill = "white", colour = NA),
      legend.position = if (mode == "kernel_glow") "right" else "none",
      legend.title = element_text(size = 8, face = "bold"),
      legend.text = element_text(size = 7.5)
    )

  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p, tag, title, lowercase_tag = lowercase_tag))
  p
}

#' 6. Clean Intercellular Chord Diagram -> Patchwork Grob (ZERO overlapping edge numbers!)
sci_chord_network_grob <- function(
  edge_df, source_col = "source", target_col = "target", weight_col = "weight",
  highlight_sources = NULL, palette = "npg", tag = NULL, title = NULL, lowercase_tag = FALSE
) {
  suppressPackageStartupMessages(library(circlize))
  nodes <- unique(c(as.character(edge_df[[source_col]]), as.character(edge_df[[target_col]])))
  grid_cols <- get_sci_palette(palette, length(nodes))
  names(grid_cols) <- nodes

  link_cols <- grid_cols[as.character(edge_df[[source_col]])]
  if (!is.null(highlight_sources)) {
    is_hi <- as.character(edge_df[[source_col]]) %in% highlight_sources
    link_cols <- ifelse(is_hi, scales::alpha(link_cols, 0.82), scales::alpha("#CBD5E1", 0.35))
  } else {
    link_cols <- scales::alpha(link_cols, 0.72)
  }

  tmp_png <- tempfile(fileext = ".png")
  grDevices::png(tmp_png, width = 1500, height = 1500, res = 300, bg = "white")
  circlize::circos.clear()
  circlize::circos.par(start.degree = 90, gap.degree = 4, track.margin = c(0.01, 0.01))
  circlize::chordDiagram(
    edge_df[, c(source_col, target_col, weight_col)],
    grid.col = grid_cols,
    col = link_cols,
    transparency = 0,
    directional = 1,
    direction.type = c("diffHeight", "arrows"),
    link.arr.type = "big.arrow",
    annotationTrack = "grid",
    preAllocateTracks = list(track.height = 0.08)
  )
  circlize::circos.trackPlotRegion(
    track.index = 1, panel.fun = function(x, y) {
      sector_name <- circlize::get.cell.meta.data("sector.index")
      xlim <- circlize::get.cell.meta.data("xlim")
      circlize::circos.text(mean(xlim), 1.15, sector_name, facing = "bending.inside", niceFacing = TRUE, cex = 0.78, font = 2)
    }, bg.border = NA
  )
  circlize::circos.clear()
  grDevices::dev.off()

  img <- magick::image_read(tmp_png)
  unlink(tmp_png)
  g <- grid::rasterGrob(as.raster(img), interpolate = TRUE)
  p <- ggplot() + annotation_custom(g) + theme_void()
  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p, tag, title, lowercase_tag = lowercase_tag, wrap_blackbox = TRUE))
  p
}

#' 7. Merged Multi-Model ROC + Bottom-Right Delta-AUC / DeLong Inset Mini-Table (aspect.ratio=1 + inside legend!)
sci_roc_with_inset_table <- function(
  roc_df, model_col = "model", fpr_col = "fpr", tpr_col = "tpr",
  inset_lines = NULL, palette = "npg", subtitle = NULL, tag = NULL, title = NULL, lowercase_tag = FALSE
) {
  models <- unique(as.character(roc_df[[model_col]]))
  cols <- get_sci_palette(palette, length(models))
  has_inset <- !is.null(inset_lines) && length(inset_lines) > 0
  leg_xy <- if (has_inset) c(0.97, 0.30) else c(0.97, 0.05)

  p <- ggplot(roc_df, aes(x = .data[[fpr_col]], y = .data[[tpr_col]], colour = .data[[model_col]])) +
    geom_abline(slope = 1, intercept = 0, linetype = "dotted", colour = "#94A3B8", linewidth = 0.45) +
    geom_path(linewidth = 0.88) +
    scale_colour_manual(values = cols, name = NULL) +
    coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
    labs(x = "1 - Specificity (False Positive Rate)", y = "Sensitivity (True Positive Rate)") +
    theme_sci_pub(legend_pos = "none") +
    theme(aspect.ratio = 1) +
    theme_legend_inside(pos = leg_xy, ncol = 1, text_size = 7.8)

  if (has_inset) {
    p <- p + annotate(
      "label", x = 0.97, y = 0.03, hjust = 1, vjust = 0,
      label = paste(inset_lines, collapse = "\n"),
      size = 2.45, fill = scales::alpha("#F8FAFC", 0.92), colour = "#0F172A",
      linewidth = 0.22
    )
  }
  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p, tag, title, subtitle_text = subtitle, lowercase_tag = lowercase_tag))
  p
}

#' 7b. Unified Calibration Curve Panel (aspect.ratio=1 + top-left inside legend; matches ROC & DCA box height 1:1!)
sci_calibration_panel <- function(
  cal_df, pred_col = "pred", obs_col = "obs", model_col = "model",
  low_col = NULL, high_col = NULL, xlab = "Predicted Event Probability", ylab = "Observed Event Fraction",
  palette = "npg", subtitle = NULL, tag = NULL, title = NULL, lowercase_tag = FALSE
) {
  models <- unique(as.character(cal_df[[model_col]]))
  cols <- get_sci_palette(palette, length(models))
  p <- ggplot(cal_df, aes(x = .data[[pred_col]], y = .data[[obs_col]], colour = .data[[model_col]])) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "#94A3B8", linewidth = 0.45)
  if (!is.null(low_col) && !is.null(high_col) && all(c(low_col, high_col) %in% colnames(cal_df))) {
    p <- p + geom_errorbar(aes(ymin = .data[[low_col]], ymax = .data[[high_col]]), width = 0.018, linewidth = 0.45, alpha = 0.72)
  }
  p <- p +
    geom_line(linewidth = 0.85) +
    geom_point(size = 2.0) +
    scale_colour_manual(values = cols, name = NULL) +
    labs(x = xlab, y = ylab) +
    theme_sci_pub(legend_pos = "none") +
    theme(aspect.ratio = 1) +
    theme_legend_inside("topleft", ncol = 1, text_size = 7.8)
  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p, tag, title, subtitle_text = subtitle, lowercase_tag = lowercase_tag))
  p
}

#' 7c. Unified Decision Curve Analysis (DCA) Panel (aspect.ratio=1 + top-right inside legend; matches ROC & Calibration!)
sci_dca_panel <- function(
  dca_df, thresh_col = "threshold", nb_col = "net_benefit", model_col = "model",
  xlab = "Threshold Probability", ylab = "Net Benefit",
  palette = "npg", subtitle = NULL, tag = NULL, title = NULL, lowercase_tag = FALSE
) {
  models <- unique(as.character(dca_df[[model_col]]))
  cols <- get_sci_palette(palette, length(models))
  p <- ggplot(dca_df, aes(x = .data[[thresh_col]], y = .data[[nb_col]], colour = .data[[model_col]], linetype = .data[[model_col]])) +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "#64748B", linewidth = 0.45) +
    geom_line(linewidth = 0.82) +
    scale_colour_manual(values = cols, name = NULL) +
    scale_linetype_discrete(name = NULL) +
    labs(x = xlab, y = ylab) +
    theme_sci_pub(legend_pos = "none") +
    theme(aspect.ratio = 1) +
    theme_legend_inside("topright", ncol = 1, text_size = 7.8)
  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p, tag, title, subtitle_text = subtitle, lowercase_tag = lowercase_tag))
  p
}

#' 8. Losslessly Embed External Rendered Sub-Panel (Headless PyMOL 3D / TCGA WSI / Vector SVG)
sci_embed_external_image_panel <- function(img_path, tag = NULL, title = NULL, lowercase_tag = FALSE) {
  stopifnot(file.exists(img_path))
  ext <- tolower(tools::file_ext(img_path))
  if (ext == "svg" && requireNamespace("rsvg", quietly = TRUE)) {
    bmp <- rsvg::rsvg_nativeraster(img_path, width = 2200)
    g <- grid::rasterGrob(bmp, interpolate = TRUE)
  } else {
    im <- magick::image_read(img_path)
    g <- grid::rasterGrob(as.raster(im), interpolate = TRUE)
  }
  p <- ggplot() + annotation_custom(g) + theme_void()
  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p, tag, title, lowercase_tag = lowercase_tag, wrap_blackbox = TRUE))
  p
}

#' 9. Stick-Free S-Curve / Hockey-Stick Rank Plot (for Drug / CRISPR / Gene Screens > 30 candidates)
sci_scurve_rank_panel <- function(
  df, score_col, label_col, status_col = NULL, highlight_ids = NULL,
  xlab = "Candidate Rank", ylab = " Perturbation / Mimicry Z-Score",
  hline = NULL, subtitle = NULL, tag = NULL, title = NULL, lowercase_tag = FALSE
) {
  d <- df[order(df[[score_col]], decreasing = TRUE), , drop = FALSE]
  d$rank_idx <- seq_len(nrow(d))
  d$is_hit <- if (!is.null(highlight_ids)) as.character(d[[label_col]]) %in% as.character(highlight_ids) else (d$rank_idx <= 5)

  p <- ggplot(d, aes(x = rank_idx, y = .data[[score_col]]))
  if (!is.null(hline)) {
    p <- p + geom_hline(yintercept = hline, linetype = "dashed", colour = "#94A3B8", linewidth = 0.42)
  }
  if (!is.null(status_col) && status_col %in% colnames(d)) {
    lvls <- unique(as.character(d[[status_col]]))
    cols <- get_sci_palette("teal_coral", length(lvls))
    p <- p +
      geom_point(data = d[!d$is_hit, , drop = FALSE], aes(colour = .data[[status_col]]), size = 1.35, alpha = 0.55) +
      geom_point(data = d[d$is_hit, , drop = FALSE], colour = "#0F172A", size = 3.8, alpha = 0.22) +
      geom_point(data = d[d$is_hit, , drop = FALSE], aes(colour = .data[[status_col]]), size = 2.65) +
      scale_colour_manual(values = cols, name = NULL)
  } else {
    p <- p +
      geom_point(data = d[!d$is_hit, , drop = FALSE], colour = "#64748B", size = 1.35, alpha = 0.52) +
      geom_point(data = d[d$is_hit, , drop = FALSE], colour = "#7C3AED", size = 4.0, alpha = 0.20) +
      geom_point(data = d[d$is_hit, , drop = FALSE], colour = "#6D28D9", size = 2.65)
  }
  if (any(d$is_hit)) {
    p <- p + ggrepel::geom_label_repel(
      data = d[d$is_hit, , drop = FALSE],
      aes(label = .data[[label_col]]),
      size = 2.65, fontface = "bold", fill = scales::alpha("#FFFFFF", 0.90),
      colour = "#0F172A", label.size = 0.22, box.padding = 0.35, min.segment.length = 0,
      max.overlaps = Inf, seed = 42
    )
  }
  p <- p + labs(x = xlab, y = ylab) + theme_sci_pub(legend_pos = "none")
  if (!is.null(status_col) && status_col %in% colnames(d)) {
    p <- p + theme_legend_inside("topright", ncol = 1, text_size = 7.8)
  }
  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p, tag, title, subtitle_text = subtitle, lowercase_tag = lowercase_tag))
  p
}

#' 10. Cross-Modal / Multi-Cohort Effect-Size Dot-Heatmap with Significance Stars & ND Markers
sci_effect_dot_heatmap <- function(
  df, row_col = "gene", col_col = "modality", effect_col = "effect", p_col = "p_val",
  nd_col = NULL, effect_lim = 1.5, effect_name = "Effect (β / log2FC)",
  subtitle = NULL, tag = NULL, title = NULL, lowercase_tag = FALSE
) {
  d <- df
  d$is_nd <- if (!is.null(nd_col) && nd_col %in% colnames(d)) as.logical(d[[nd_col]]) else is.na(d[[effect_col]])
  d$eff_cap <- pmax(pmin(d[[effect_col]], effect_lim), -effect_lim)
  d$neg_log_p <- ifelse(is.na(d[[p_col]]) | d$is_nd, 0.2, pmin(-log10(pmax(d[[p_col]], 1e-12)), 8.0))
  d$star_lbl <- ifelse(
    d$is_nd, "",
    ifelse(d[[p_col]] < 0.001, "***", ifelse(d[[p_col]] < 0.01, "**", ifelse(d[[p_col]] < 0.05, "*", "")))
  )

  obs_d <- d[!d$is_nd, , drop = FALSE]
  nd_d <- d[d$is_nd, , drop = FALSE]

  p <- ggplot(d, aes(x = .data[[col_col]], y = .data[[row_col]])) +
    geom_tile(fill = "#F8FAFC", colour = "#E2E8F0", linewidth = 0.4) +
    geom_point(data = obs_d, aes(size = neg_log_p, fill = eff_cap), shape = 21, colour = "#1E293B", stroke = 0.45) +
    geom_text(data = obs_d, aes(label = star_lbl), vjust = 0.72, size = 3.1, fontface = "bold", colour = "#0F172A") +
    scale_fill_gradient2(low = "#2166AC", mid = "#FFFFFF", high = "#B2182B", midpoint = 0, limits = c(-effect_lim, effect_lim), name = effect_name) +
    scale_size_continuous(range = c(3.2, 8.8), name = expression(-log[10](italic(P)))) +
    labs(x = NULL, y = NULL) +
    theme_sci_pub(legend_pos = "right") +
    theme(
      axis.text.y = element_text(face = "italic", size = 8.5),
      axis.text.x = element_text(angle = 22, hjust = 1, face = "bold", size = 8.2),
      panel.grid.major.y = element_blank()
    )

  if (nrow(nd_d) > 0) {
    p <- p + geom_text(data = nd_d, label = "ND", size = 2.6, fontface = "bold", colour = "#94A3B8")
  }
  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p, tag, title, subtitle_text = subtitle, lowercase_tag = lowercase_tag))
  p
}

#' 11. Deconfounded Dumbbell Shift Plot (Hollow Baseline -> Solid Adjusted Effect)
sci_dumbbell_shift_panel <- function(
  df, label_col, raw_col = "raw_eff", adj_col = "adj_eff",
  raw_label = "Unadjusted Baseline", adj_label = "Deconfounded / Adjusted",
  null_val = 0.0, xlab = "Effect Size (β or log-HR)",
  subtitle = NULL, tag = NULL, title = NULL, lowercase_tag = FALSE
) {
  d <- df[seq_len(nrow(df)), , drop = FALSE]
  d$row_idx <- rev(seq_len(nrow(d)))
  zebra_df <- d[d$row_idx %% 2 == 0, , drop = FALSE]

  pts_long <- rbind(
    data.frame(row_idx = d$row_idx, val = d[[raw_col]], state = raw_label, stringsAsFactors = FALSE),
    data.frame(row_idx = d$row_idx, val = d[[adj_col]], state = adj_label, stringsAsFactors = FALSE)
  )
  pts_long$state <- factor(pts_long$state, levels = c(raw_label, adj_label))

  p <- ggplot(d, aes(y = row_idx)) +
    geom_rect(
      data = zebra_df,
      aes(ymin = row_idx - 0.44, ymax = row_idx + 0.44, xmin = -Inf, xmax = Inf),
      inherit.aes = FALSE, fill = "#F1F5F9"
    ) +
    geom_vline(xintercept = null_val, linetype = "dashed", colour = "#64748B", linewidth = 0.45) +
    geom_segment(
      aes(x = .data[[raw_col]], xend = .data[[adj_col]], y = row_idx, yend = row_idx),
      colour = "#475569", linewidth = 0.85,
      arrow = grid::arrow(length = unit(1.8, "mm"), type = "open")
    ) +
    geom_point(
      data = pts_long,
      aes(x = val, y = row_idx, shape = state, fill = state, colour = state),
      size = 3.0, stroke = 0.9
    ) +
    scale_shape_manual(values = stats::setNames(c(21, 19), c(raw_label, adj_label)), name = NULL) +
    scale_fill_manual(values = stats::setNames(c("#FFFFFF", "#0F766E"), c(raw_label, adj_label)), name = NULL) +
    scale_colour_manual(values = stats::setNames(c("#475569", "#0F766E"), c(raw_label, adj_label)), name = NULL) +
    scale_y_continuous(breaks = d$row_idx, labels = d[[label_col]]) +
    labs(x = xlab, y = NULL) +
    theme_sci_pub(legend_pos = "none") +
    theme_legend_inside("bottomright", ncol = 1, text_size = 7.8) +
    theme(
      axis.line.y = element_blank(),
      axis.ticks.y = element_blank(),
      axis.text.y = element_text(face = "bold", size = 8.2),
      panel.grid.major.y = element_blank()
    )

  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p, tag, title, subtitle_text = subtitle, lowercase_tag = lowercase_tag))
  p
}

#' 12. Group / PCA Scatter with Honest Envelope (Convex Hull for n=6..14; Normal Ellipse only for n>=15) + Transparent Stat Badge
sci_scatter_hull_panel <- function(
  df, x_col, y_col, group_col, xlab = "PC1", ylab = "PC2",
  stat_lines = NULL, palette = "npg", subtitle = NULL, tag = NULL, title = NULL, lowercase_tag = FALSE
) {
  df[[group_col]] <- as.factor(df[[group_col]])
  lvls <- levels(df[[group_col]])
  cols <- get_sci_palette(palette, length(lvls))
  grp_counts <- table(df[[group_col]])
  min_n <- min(as.integer(grp_counts))

  p <- ggplot(df, aes(x = .data[[x_col]], y = .data[[y_col]], colour = .data[[group_col]], fill = .data[[group_col]]))
  if (min_n >= 15) {
    p <- p + stat_ellipse(geom = "polygon", level = 0.95, alpha = 0.14, linewidth = 0.45)
  } else if (min_n >= 6 && requireNamespace("ggforce", quietly = TRUE)) {
    p <- p + ggforce::geom_mark_hull(aes(group = .data[[group_col]]), concavity = 5, expand = unit(2.2, "mm"), radius = unit(2.2, "mm"), alpha = 0.14, linewidth = 0.42, show.legend = FALSE)
  }
  p <- p +
    geom_point(size = 2.1, alpha = 0.88) +
    scale_colour_manual(values = cols, name = NULL) +
    scale_fill_manual(values = cols, name = NULL) +
    labs(x = xlab, y = ylab) +
    theme_sci_pub(legend_pos = "none") +
    theme_legend_inside("topleft", ncol = 1, text_size = 7.8)

  if (!is.null(stat_lines) && length(stat_lines) > 0) {
    xr <- range(df[[x_col]], na.rm = TRUE)
    yr <- range(df[[y_col]], na.rm = TRUE)
    p <- p + annotate(
      "text",
      x = xr[2] - 0.02 * diff(xr),
      y = yr[2] - 0.02 * diff(yr),
      hjust = 1, vjust = 1,
      label = paste(stat_lines, collapse = "\n"),
      size = 2.75, fontface = "italic", colour = "#1E293B"
    )
  }
  if (!is.null(tag) && !is.null(title)) return(style_sci_panel(p, tag, title, subtitle_text = subtitle, lowercase_tag = lowercase_tag))
  p
}

# Convenient canonical aliases matching figure-table-standard.md v3.1
wrap_complex_heatmap      <- sci_complex_heatmap_grob
plot_raincloud_box        <- sci_raincloud_panel
plot_table_forest         <- sci_forest_table_grob
plot_risk_triad           <- sci_risk_triad_grob
plot_velvet_umap          <- sci_umap_manifold_panel
plot_clean_chord          <- sci_chord_network_grob
plot_roc_with_delta_inset <- sci_roc_with_inset_table
plot_calibration_curve    <- sci_calibration_panel
plot_dca_curve            <- sci_dca_panel
plot_scurve_rank          <- sci_scurve_rank_panel
plot_effect_dot_heatmap   <- sci_effect_dot_heatmap
plot_dumbbell_shift       <- sci_dumbbell_shift_panel
plot_scatter_hull         <- sci_scatter_hull_panel

# ==============================================================================
# Self-Test CLI Demo: Asymmetric 6-Panel Tier-1 Composite Figure Showcase
# ==============================================================================
if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  idx <- which(args == "--demo")
  if (length(idx) == 1 && length(args) >= idx + 1) {
    out_png <- args[idx + 1]
    set.seed(20261125)

    # Mock multi-omics high-dimensional data
    n_pat <- 90
    mat <- matrix(rnorm(8 * n_pat), nrow = 8, dimnames = list(paste0("GENE", 1:8), paste0("P", 1:n_pat)))
    grp <- rep(c("Responder", "Non-Responder"), each = n_pat / 2)
    mat[1:4, grp == "Non-Responder"] <- mat[1:4, grp == "Non-Responder"] + 1.15
    mat[5:8, grp == "Non-Responder"] <- mat[5:8, grp == "Non-Responder"] - 0.95
    anno_df <- data.frame(Response = grp, Stage = sample(c("I-II", "III-IV"), n_pat, replace = TRUE), row.names = colnames(mat))
    eff_vec <- rowMeans(mat[, grp == "Non-Responder"]) - rowMeans(mat[, grp == "Responder"])

    pA <- sci_complex_heatmap_grob(mat, sample_anno_df = anno_df, row_effect_vec = eff_vec, col_split = grp, tag = "A", title = "Multi-Cohort Expression Landscape")

    rc_df <- data.frame(
      Subgroup = rep(c("Normal", "Premalignant", "Invasive"), each = 45),
      Score = c(rnorm(45, -0.6, 0.5), rnorm(45, 0.1, 0.55), rnorm(45, 0.95, 0.6))
    )
    rc_df$Subgroup <- factor(rc_df$Subgroup, levels = c("Normal", "Premalignant", "Invasive"))
    pB <- sci_raincloud_panel(rc_df, "Subgroup", "Score", ylab = "Module Score (SD)", stat_note = "Kruskal-Wallis P = 1.4e-9", tag = "B", title = "Stagewise Donor Score Progression")

    umap_df <- rbind(
      data.frame(UMAP1 = rnorm(900, -3, 1.1), UMAP2 = rnorm(900, 2, 1.0), cell_type = "Endothelial"),
      data.frame(UMAP1 = rnorm(1100, 2.5, 1.3), UMAP2 = rnorm(1100, 2.2, 1.1), cell_type = "CAF"),
      data.frame(UMAP1 = rnorm(1200, 0.2, 1.2), UMAP2 = rnorm(1200, -2.6, 1.1), cell_type = "Malignant"),
      data.frame(UMAP1 = rnorm(700, -3.5, 0.9), UMAP2 = rnorm(700, -2.0, 0.9), cell_type = "CD8+ T")
    )
    pC <- sci_umap_manifold_panel(umap_df, mode = "velvet_cluster", tag = "C", title = "Single-Cell Microenvironment")
    pD <- sci_umap_manifold_panel(umap_df, mode = "kernel_glow", dark_bg = TRUE, tag = "D", title = "Pathway Kernel Density Shift")

    edges <- data.frame(
      source = c("CAF", "CAF", "Malignant", "Malignant", "Endothelial", "CD8+ T"),
      target = c("Endothelial", "Malignant", "Endothelial", "CD8+ T", "CD8+ T", "Malignant"),
      weight = c(0.85, 0.72, 0.64, 0.48, 0.35, 0.22)
    )
    pE <- sci_chord_network_grob(edges, highlight_sources = c("CAF", "Malignant"), tag = "E", title = "Ligand-Receptor Signaling Topology")

    for_df <- data.frame(
      cohort = c("TCGA Discovery", "GSE62254 External", "GSE15459 External", "ESTIMATE Purity-Adj."),
      n = c(375, 300, 192, 300),
      est = c(2.14, 1.89, 1.76, 1.82),
      low = c(1.52, 1.34, 1.18, 1.28),
      high = c(3.01, 2.66, 2.62, 2.59),
      p_txt = c("P=1.2e-5", "P=2.8e-4", "P=0.005", "P=8.4e-4")
    )
    pF <- sci_forest_table_grob(for_df, label_col = "cohort", n_col = "n", log_scale = TRUE, xlab = "Adjusted HR (95% CI)", tag = "F", title = "Multi-Cohort Confirmatory Validation")

    # Asymmetric Hero + Satellite Layout
    top_row <- (pA | pB) + plot_layout(widths = c(1.55, 1.0))
    mid_row <- (pC | pD | pE) + plot_layout(widths = c(1.0, 1.12, 1.0))
    full_fig <- (top_row / mid_row / pF) + plot_layout(heights = c(1.25, 1.05, 0.78))

    dir.create(dirname(out_png), recursive = TRUE, showWarnings = FALSE)
    ggplot2::ggsave(out_png, full_fig, width = 15.5, height = 15.0, dpi = 300, bg = "white")
    cat(sprintf("[OK] Rendered Tier-1 asymmetric composite R demo: %s\n", out_png))
  }

  idx_h <- which(args == "--demo-hybrid")
  if (length(idx_h) == 1 && length(args) >= idx_h + 1) {
    out_png <- args[idx_h + 1]
    set.seed(20261126)

    # A: Stick-Free S-Curve Drug Screen (replaces 161-stick comb lollipop)
    n_cmpd <- 160
    rk <- seq_len(n_cmpd)
    z_sc <- 8.3 + 3.4 * exp(-rk / 18) + rnorm(n_cmpd, 0, 0.08)
    scr_df <- data.frame(
      compound = paste0("CMPD-", rk),
      z_sum = z_sc,
      safety = ifelse(rk %in% c(1, 4, 20), "Excluded: Safety Warning", "Clean Safety Profile"),
      stringsAsFactors = FALSE
    )
    scr_df$compound[c(1, 7, 20, 33)] <- c("#1 R-847", "#7 Propentofylline (Lead)", "#20 Enalapril", "#33 Ivacaftor")
    pA <- plot_scurve_rank(
      scr_df, "z_sum", "compound", status_col = "safety",
      highlight_ids = c("#1 R-847", "#7 Propentofylline (Lead)", "#20 Enalapril", "#33 Ivacaftor"),
      xlab = "Compound Rank (160 Clean Structures)", ylab = "Bidirectional Mimicry Z-Score",
      subtitle = "LINCS Perturbation Reversal Screen", tag = "A", title = "Stick-Free S-Curve Drug Screen"
    )

    # B: Cross-Modal Effect Dot-Heatmap with Stars & ND (replaces multi-facet dot-whisker)
    genes <- c("SIRT5", "SUCLA2", "SUCLG1", "SLC25A4", "MDH2", "FBXO32")
    mods <- c("Discovery mRNA", "External mRNA", "Aging Proteome", "Training Proteome")
    dh_df <- expand.grid(gene = genes, modality = mods, stringsAsFactors = FALSE)
    dh_df$effect <- c(
      -0.82, -0.68, -0.71, -0.94, -0.76,  1.12,
      -0.64, -0.51, -0.58, -0.79, -0.61,  0.88,
      -0.06, -0.05, -0.08, -0.07, -0.04,  0.42,
       0.12,  0.08,  0.06,  0.15,  0.09,  NA
    )
    dh_df$p_val <- c(
      0.0004, 0.002, 0.001, 0.0001, 0.0008, 0.0002,
      0.006,  0.018, 0.009, 0.0012, 0.007,  0.003,
      0.64,   0.71,  0.52,  0.58,   0.77,   0.014,
      0.48,   0.62,  0.70,  0.41,   0.59,   NA
    )
    dh_df$is_nd <- is.na(dh_df$effect)
    pB <- plot_effect_dot_heatmap(
      dh_df, row_col = "gene", col_col = "modality", effect_col = "effect", p_col = "p_val", nd_col = "is_nd",
      subtitle = "mRNA Shift vs Stable Parent Proteome", tag = "B", title = "Cross-Modal Multi-Cohort Concordance"
    )

    # C: Deconfounded Dumbbell Shift Plot (replaces duplicate baseline/adjusted errorbar rows)
    db_df <- data.frame(
      cohort = c("Baseline Old vs Young (n=52)", "12-Wk Resistance Training (n=23)", "GSE111016 Sarcopenia (n=40)", "Specificity vs GPI Anchor (n=23)"),
      raw_eff = c(-0.71, 0.94, -0.88, 1.42),
      adj_eff = c(-0.38, 1.21, -0.69, 1.66)
    )
    pC <- plot_dumbbell_shift(
      db_df, "cohort", "raw_eff", "adj_eff",
      raw_label = "Unadjusted Primary", adj_label = "OXPHOS & Purity Adjusted",
      xlab = "Standardized Effect β", subtitle = "Preservation of Direction After Deconfounding",
      tag = "C", title = "Deconfounding Sensitivity Shift"
    )

    # D: Honest Convex Hull Scatter (n=10 per group -> rounded hull, NOT invalid normal ellipse!) + Transparent Stat Badge
    sc_df <- rbind(
      data.frame(PC1 = rnorm(10, -2.1, 0.7), PC2 = rnorm(10, 1.2, 0.65), Group = "Healthy Donor (n=10)"),
      data.frame(PC1 = rnorm(10, 2.0, 0.8), PC2 = rnorm(10, -1.1, 0.7), Group = "Sarcopenia (n=10)")
    )
    pD <- plot_scatter_hull(
      sc_df, "PC1", "PC2", "Group", xlab = "Latent Axis 1 (38.4%)", ylab = "Latent Axis 2 (19.2%)",
      stat_lines = c("PERMANOVA R² = 0.41", "Permutation P = 0.0012"),
      subtitle = "Non-Parametric Convex Hull (6 ≤ n < 15)", tag = "D", title = "Donor-Level Latent Separation"
    )

    full_hybrid <- ((pA | pB) / (pC | pD)) + plot_layout(heights = c(1.05, 1.0))
    dir.create(dirname(out_png), recursive = TRUE, showWarnings = FALSE)
    ggplot2::ggsave(out_png, full_hybrid, width = 14.2, height = 10.8, dpi = 300, bg = "white")
    cat(sprintf("[OK] Rendered Hybrid Anti-Lollipop Showcase: %s\n", out_png))
  }
}
