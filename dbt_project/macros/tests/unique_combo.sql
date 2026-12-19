{# Custom generic test: fails if the combination of `columns` is not unique. #}
{% test unique_combo(model, columns) %}
    select
        {{ columns | join(', ') }},
        count(*) as n_rows
    from {{ model }}
    group by {{ columns | join(', ') }}
    having count(*) > 1
{% endtest %}
