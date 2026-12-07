/* Catalog side of the page: loads /api/products and handles search, category chips and the stock filter. */
(() => {
  const searchEl = document.getElementById('search');
  const chipsEl = document.getElementById('chips');
  const stockEl = document.getElementById('in-stock-only');
  const statusEl = document.getElementById('catalog-status');
  const productsEl = document.getElementById('products');

  const view = { products: [], categories: [], currency: 'EGP', category: 'All', query: '', inStockOnly: false };

  const formatPrice = (price) => (Number.isInteger(price) ? String(price) : price.toFixed(2)) + ' ' + view.currency;

  const stockBadge = (product) => {
    if (product.stock <= 0) return ['Out of stock', 'none'];
    if (product.stock <= 5) return ['Only ' + product.stock + ' left', 'low'];
    return ['In stock', 'ok'];
  };

  const matches = (product) => {
    if (view.category !== 'All' && product.category !== view.category) return false;
    if (view.inStockOnly && product.stock <= 0) return false;
    const haystack = [product.name, product.brand, product.category, product.size].join(' ').toLowerCase();
    return view.query.split(/\s+/).filter(Boolean).every((word) => haystack.includes(word));
  };

  function renderChips() {
    chipsEl.replaceChildren();
    ['All', ...view.categories].forEach((category) => {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'chip' + (category === view.category ? ' active' : '');
      chip.textContent = category;
      chip.addEventListener('click', () => { view.category = category; renderChips(); renderProducts(); });
      chipsEl.appendChild(chip);
    });
  }

  function renderProducts() {
    const shown = view.products.filter(matches);
    productsEl.replaceChildren();
    statusEl.textContent = shown.length
      ? shown.length + ' of ' + view.products.length + ' products'
      : 'No products match your search.';

    shown.forEach((product) => {
      const card = document.createElement('div');
      card.className = 'product' + (product.stock <= 0 ? ' out' : '');

      const name = document.createElement('div');
      name.className = 'name';
      name.textContent = product.name;

      const meta = document.createElement('div');
      meta.className = 'meta';
      meta.textContent = product.brand + ' \u00b7 ' + product.size;

      const price = document.createElement('div');
      price.className = 'price';
      price.textContent = formatPrice(product.price);

      const [label, kind] = stockBadge(product);
      const badge = document.createElement('span');
      badge.className = 'badge ' + kind;
      badge.textContent = label;

      const desc = document.createElement('div');
      desc.className = 'desc';
      desc.textContent = product.description;

      card.append(name, meta, price, badge, desc);
      productsEl.appendChild(card);
    });
  }

  async function loadCatalog() {
    try {
      const response = await fetch('/api/products');
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || response.statusText);
      view.products = data.products;
      view.categories = data.categories;
      view.currency = data.currency;
      renderChips();
      renderProducts();
    } catch (err) {
      statusEl.textContent = 'Could not load the catalog: ' + err.message;
    }
  }

  searchEl.addEventListener('input', () => { view.query = searchEl.value.trim().toLowerCase(); renderProducts(); });
  stockEl.addEventListener('change', () => { view.inStockOnly = stockEl.checked; renderProducts(); });
  loadCatalog();
})();
