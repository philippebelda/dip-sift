#import "@preview/tablex:0.0.9": hlinex, tablex, vlinex // optional, for fancier tables
#import "@preview/datify:1.0.1": custom-date-format


// Cover page
#let cover-page(
  coursename,
  reporttype,
  report-title,
  advisor,
  students,
) = {
  set page(numbering: none)
  set align(center)

  text(size: 1em)[
    #upper[VIETNAM NATIONAL UNIVERSITY HO CHI MINH CITY] \
    #upper[HO CHI MINH CITY UNIVERSITY OF TECHNOLOGY ] \
    #upper[Faculty of Computer Science and Engineering] \
  ]

  v(2em)
  image("hcmut-logo.webp", width: 5cm)

  v(2em)
  text(size: 1.3em, weight: "bold")[#coursename]

  v(0.5em)
  line(length: 80%)
  v(2em)

  text(size: 1.3em, weight: "bold")[#reporttype]
  v(1em)
  text(size: 2em, weight: "bold")[#report-title]

  line(length: 80%, stroke: .12em)
  v(2em)

  align(left)[
    #set align(center)
    #table(
      columns: 3,
      stroke: none,
      column-gutter: 1em,
      align: left,
      [Advisor(s):], [#advisor], [],
      ..students
        .enumerate()
        .map(((i, s)) => (
          if i == 0 [Student(s):] else [],
          s.at(0),
          s.at(1),
        ))
        .flatten(),
    )
  ]

  v(1fr)
  upper[Ho Chi Minh City,
    #custom-date-format(
      datetime.today(),
      pattern: "dd MMMM yyyy",
      lang: "en",
    )]
  v(1fr)
  pagebreak()
}

#let hcmut(
  coursename,
  reporttype: "Progress Report",
  report-title: "Assignement 1",
  advisor: "",
  students: (
    ("student_name", "student_id"),
  ),
  body,
) = {
  let conf(doc) = {
    set document(title: report-title)
    set page(
      paper: "a4",
      margin: (top: 2.5cm, bottom: 2.5cm, left: 3cm, right: 2cm),
      numbering: "1",
      footer: context {
        set align(center)
        set text(size: .9em)
        [
          #coursename #h(1fr) Page #counter(page).get().first() / #counter(page).final().first()
        ]
      },
    )
    set text(font: "New Computer Modern", size: 12pt, lang: "en")
    set heading(numbering: "I.1.")

    set par(justify: true)
    set figure(numbering: "1a")
    show heading.where(label: <no-num>): set heading(numbering: none)

    doc
  }
  show: conf

  cover-page(coursename, reporttype, report-title, advisor, students)
  body
}
