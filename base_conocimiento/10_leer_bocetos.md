# Cómo se lee un boceto a mano

Fuente: lo que he visto pasando bocetos a limpio y probando el modelo de visión (qwen3.5:4b) en la preparación del proyecto.

## El formato de la lectura

La lectura que recibe el agente es una línea por aparato: "Cuadro: garaje", "Obra: ...", "IGA: 4x25 A", "DIF 2x40 A 30 mA" y debajo de cada diferencial sus circuitos con un guion ("- 2x10 A Alumbrado"). Si un valor no se lee bien se le pone un ? al lado ("300? mA", "2x16? A"). También se puede escribir la descripción en texto libre, como se la dictaría el técnico a alguien por teléfono, y el agente la pasa a ese formato.

## Lo que más confunde el modelo de visión

Los números: 1 y 7, 3 y 8, "25" y "63" en letra pequeña, y sobre todo la sensibilidad (pone 300 mA en casi todos los diferenciales). Se inventa rótulos que tienen sentido en otro tipo de edificio ("Sala Reuniones", "Alcantarilla" en un garaje). Por eso el agente compara cada rótulo con el archivo y pregunta los que no encuentra, y compara el IGA leído con el que se esperaría por los circuitos.

## Qué hacer con una duda

Una duda no se resuelve inventando: se le pregunta al técnico con la pista de lo que se hace normalmente ("en el archivo, los alumbrados van con 30 mA en el 93 % de los casos, ¿es de 30?"). Si el técnico no lo sabe, se deja como estaba y se marca para revisarlo en el plano.

## Lo que el agente no hace

No dibuja el plano (eso es otro programa) ni lee la foto (eso es el modelo de visión). Tampoco da por bueno un cuadro con errores ni cambia los datos del boceto sin decirlo: todo cambio de rótulo sale en la lista "leído -> limpio".
