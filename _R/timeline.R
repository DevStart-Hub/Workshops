# Builds the workshops timeline HTML from WorkshopsTimeline.csv.
# Rows in the CSV are expected in chronological order (oldest first).
#
# newest_first  : TRUE shows the newest workshops at the top.
# collapse_past : TRUE groups past workshops in a collapsible block that only
#                 shows a faded preview of the first one, plus a toggle button.

library(readr)

timeline_item_html <- function(item, index) {
  current_value <- toupper(trimws(as.character(item$current)))
  is_current <- !is.na(item$current) && current_value %in% c("TRUE", "1", "YES")

  classes <- if (is_current) "timeline-item" else "timeline-item past"

  location_html <- ""
  if ("location" %in% names(item) && !is.na(item$location)) {
    location_html <- sprintf('        <div class="timeline-location">%s</div>\n', item$location)
  }

  has_link <- !is.na(item$link) && item$link != ""
  has_button <- "button_link" %in% names(item) && !is.na(item$button_link) && item$button_link != ""

  # Badges shown under the description of active/upcoming workshops
  badges_html <- ""
  if (is_current) {
    button_html <- ""
    if (has_button) {
      button_text <- item$button_text
      if (is.na(button_text) || button_text == "") button_text <- "Click to register"
      button_html <- sprintf(
        '<a href="%s" class="timeline-badge timeline-action" target="_blank" rel="noopener">%s</a>',
        item$button_link, button_text)
    }
    badges_html <- sprintf(
      '        <div class="timeline-badges"><span class="timeline-badge timeline-upcoming">Upcoming</span>%s</div>\n',
      button_html)
  }

  # When the card also holds a button, the card link is a "stretched" link on
  # the title, because anchors can't be nested.
  title_html <- sprintf('        <h3>%s</h3>\n', item$title)
  if (has_link && !has_button) {
    content_open <- sprintf('      <a href="%s" class="timeline-content">\n', item$link)
    content_close <- '      </a>\n'
  } else if (has_link) {
    content_open <- '      <div class="timeline-content">\n'
    content_close <- '      </div>\n'
    title_html <- sprintf('        <h3><a href="%s" class="timeline-card-link">%s</a></h3>\n', item$link, item$title)
  } else {
    content_open <- '      <div class="timeline-content timeline-no-link">\n'
    content_close <- '      </div>\n'
  }

  paste0(
    sprintf('    <div class="%s" id="timeline-event-%s">\n', classes, index),
    '      <div class="timeline-date-container">\n',
    sprintf('        <div class="timeline-date">%s</div>\n', item$date),
    location_html,
    '      </div>\n',
    '      <div class="timeline-center">\n',
    '        <div class="timeline-line"></div>\n',
    '        <div class="timeline-icon"></div>\n',
    '      </div>\n',
    content_open,
    title_html,
    sprintf('        <p>%s</p>\n', item$description),
    badges_html,
    content_close,
    '    </div>\n\n'
  )
}

build_timeline <- function(csv = "WorkshopsTimeline.csv",
                           newest_first = FALSE,
                           collapse_past = FALSE) {
  data <- read_csv(csv, show_col_types = FALSE)
  data$.index <- seq_len(nrow(data))
  if (newest_first) data <- data[rev(seq_len(nrow(data))), ]

  items <- vapply(seq_len(nrow(data)),
                  function(i) timeline_item_html(data[i, ], data$.index[i]),
                  character(1))

  wrapper_class <- if (collapse_past) "timeline-wrapper timeline-stacked" else "timeline-wrapper"
  out <- sprintf('<div class="%s">\n  <div class="timeline-container">\n\n', wrapper_class)

  if (collapse_past) {
    is_past <- grepl('class="timeline-item past"', items, fixed = TRUE)
    out <- paste0(out, paste(items[!is_past], collapse = ""))
    if (any(is_past)) {
      out <- paste0(out,
        '  <div class="timeline-past is-collapsed" id="timeline-past" inert>\n',
        paste(items[is_past], collapse = ""),
        '  </div>\n',
        '  <div class="timeline-past-toggle-row">\n',
        '    <button type="button" class="timeline-past-toggle" aria-expanded="false" aria-controls="timeline-past">',
        '<span class="timeline-past-toggle-label">Past workshops</span>',
        '<svg class="timeline-past-toggle-icon" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">',
        '<path d="M3 6l5 5 5-5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        '</button>\n',
        '  </div>\n')
    }
  } else {
    out <- paste0(out, paste(items, collapse = ""))
  }

  paste0(out, '  </div>\n</div>\n')
}
