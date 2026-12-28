Supplemental technical information
==================================

Technical detail behind extensions made to mf6adj after the original
publication. Each chapter is self-contained.

* **Instantaneous performance measures** -- a third measure form alongside the
  direct and residual forms, which reports the response of a quantity at one time
  to a stress applied during the same time step.
* **Formulation and exactness** -- when a sensitivity is exact and when it is
  approximate, under the standard and Newton-Raphson formulations.
* **Storage** -- how storage connects one time step to the next in the adjoint,
  and how the specific-storage and specific-yield terms are selected to match
  MODFLOW 6.
* **Lake Package** -- the lake water balance added to the adjoint, so a
  sensitivity includes the response of the lake stage.
* **Streamflow Routing Package** -- the same treatment for reach depths,
  including the routing of water between reaches and diversions.
* **Multi-Aquifer Well Package** -- the exchange between a well and the aquifer,
  and the sensitivities to well rates, heads, and connection conductances.
* **Horizontal Flow Barrier Package** -- how a barrier changes the sensitivity
  to hydraulic conductivity, and the sensitivity to the hydraulic characteristic.
* **Unsaturated Zone Flow Package** -- the derivatives of recharge, discharge to
  land surface, and evapotranspiration with respect to the head.

The document is written in LaTeX and lives in ``docs/SuppInfo``. Build it
locally with ``make`` in that directory, which writes ``mf6adjsuppinfo.pdf``.
The copy shown below is built by the documentation workflow and downloaded into
this site with the rendered notebooks.

.. only:: html

   .. raw:: html

      <object data="mf6adjsuppinfo.pdf" type="application/pdf"
              width="100%" height="1040px" style="border: 1px solid #ccc;">
        <p>This browser will not display the document in the page.
           <a href="mf6adjsuppinfo.pdf">Open it in a new tab</a> instead.</p>
      </object>

   :download:`Download the supplemental technical information (PDF)
   <examples/mf6adjsuppinfo.pdf>`
