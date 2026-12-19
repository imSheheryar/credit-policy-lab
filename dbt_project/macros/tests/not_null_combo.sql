{# Custom generic test: fails if any of `columns` is null. #}
{% test not_null_combo(model, columns) %}
    select *
    from {{ model }}
    where
    {% for col in columns %}
        {{ col }} is null {% if not loop.last %}or{% endif %}
    {% endfor %}
{% endtest %}
