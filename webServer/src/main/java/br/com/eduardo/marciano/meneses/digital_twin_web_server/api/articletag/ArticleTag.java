package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.articletag;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.Tag;
import jakarta.persistence.EmbeddedId;
import jakarta.persistence.Entity;
import jakarta.persistence.FetchType;
import jakarta.persistence.JoinColumn;
import jakarta.persistence.ManyToOne;
import jakarta.persistence.MapsId;
import jakarta.persistence.Table;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.Setter;

@Entity
@Table(name = "article_tags")
@Getter @Setter
@NoArgsConstructor
public class ArticleTag {

	@EmbeddedId
	private ArticleTagId id;

	@MapsId("articleId")
	@ManyToOne(fetch = FetchType.LAZY, optional = false)
	@JoinColumn(name = "article_id", nullable = false)
	private Article article;

	@MapsId("tagId")
	@ManyToOne(fetch = FetchType.LAZY, optional = false)
	@JoinColumn(name = "tag_id", nullable = false)
	private Tag tag;
}
