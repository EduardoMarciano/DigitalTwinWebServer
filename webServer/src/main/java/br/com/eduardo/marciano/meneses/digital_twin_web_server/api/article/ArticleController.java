package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article;

import org.jspecify.annotations.NonNull;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/articles")
public class ArticleController {

	@Autowired
	private ArticleService articleService;

	@GetMapping
	public ResponseEntity<@NonNull Page<@NonNull ArticleResponse>> findAll(Pageable pageable) {
		return ResponseEntity.ok(this.articleService.findAll(pageable));
	}

	@GetMapping("/{id}")
	public ResponseEntity<@NonNull ArticleResponse> findById(@PathVariable Long id) {
		return ResponseEntity.ok(this.articleService.findById(id));
	}

	@PostMapping("/search")
	public ResponseEntity<@NonNull Page<@NonNull ArticleResponse>> search(@RequestBody ArticleRequest request, Pageable pageable) {
		return ResponseEntity.ok(this.articleService.search(request, pageable));
	}
}
